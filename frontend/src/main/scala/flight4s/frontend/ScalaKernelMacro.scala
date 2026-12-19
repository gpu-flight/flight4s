package flight4s.frontend

import scala.annotation.experimental
import scala.quoted.*
import flight4s.core.dsl.{AtomicRef, BlockReduction, CudaDsl, DslSourcePosition}
import flight4s.core.ir.{Expr as DeviceExpr, *}
import flight4s.core.types.*

@experimental
private[frontend] object ScalaKernelMacro:
  def build[Args <: Tuple: Type, Params <: Tuple: Type](name: Expr[String],
      signature: Expr[KernelSignature[Args] { type Bindings = Params }],
      body: Expr[ScalaKernel.DeviceBindingsOf[Params] => Unit])(using Quotes)
      : Expr[Kernel[Args]] =
    import quotes.reflect.*

    def unwrapped(term: Term): Term = term match
      case Inlined(_, Nil, expansion) => unwrapped(expansion)
      case Typed(value, _) => unwrapped(value)
      case Block(Nil, value) => unwrapped(value)
      case other => other

    val (parameter, sourceBody) = unwrapped(body.asTerm) match
      case Lambda(List(parameter), sourceBody) => (parameter.symbol, sourceBody)
      case other => report.errorAndAbort("ScalaKernel requires a literal kernel-body lambda", other.pos)

    def exactPrimitive(tpe: TypeRepr): Boolean =
      Vector(TypeRepr.of[Int], TypeRepr.of[Float], TypeRepr.of[Double], TypeRepr.of[Boolean])
        .exists(_ =:= tpe.dealias)

    def primitive(tpe: TypeRepr): Boolean =
      exactPrimitive(tpe.widen)

    def exactLowPrecision(tpe: TypeRepr): Boolean =
      Vector(TypeRepr.of[Float16], TypeRepr.of[BFloat16]).exists(_ =:= tpe.dealias)

    def lowPrecision(tpe: TypeRepr): Boolean =
      exactLowPrecision(tpe.widen)

    // Storage only: 16-bit values stay outside primitive() so every value path keeps failing closed.
    def storageElement(tpe: TypeRepr): Boolean = exactPrimitive(tpe) || exactLowPrecision(tpe)

    def isPureModuleChain(term: Term): Boolean = unwrapped(term) match
      case _: This => true
      case reference: Ident =>
        reference.symbol.flags.is(Flags.Module) || reference.symbol.flags.is(Flags.Package)
      case selection: Select =>
        (selection.symbol.flags.is(Flags.Module) || selection.symbol.flags.is(Flags.Package)) &&
          isPureModuleChain(selection.qualifier)
      case _ => false

    val lowPrecisionFlow = "ScalaKernel Float16 and BFloat16 values must flow from an element read straight into " +
      "f16ToF32 or bf16ToF32, or from f32ToF16 or f32ToBF16 straight into an element write; 16-bit locals, copies, " +
      "comparisons and host conversions are not supported"

    val namedTupleSymbol = TypeRepr.of[(field: Int)].typeSymbol
    def tupleValueType(tpe: TypeRepr): TypeRepr = tpe.widen.dealias match
      case AppliedType(constructor, List(_, values)) if constructor.typeSymbol == namedTupleSymbol => values
      case other => other

    def carriesLowPrecision(tpe: TypeRepr): Boolean =
      lowPrecision(tpe) || (tupleValueType(tpe) <:< TypeRepr.of[Tuple] && (tupleValueType(tpe).widen.dealias match
        case AppliedType(_, fields) => fields.exists(carriesLowPrecision)
        case _ => false))

    def tupleElements(tpe: TypeRepr, errorPos: Position = body.asTerm.pos,
        errorMessage: String = "ScalaKernel requires a concrete parameter tuple"): List[TypeRepr] =
      tpe.dealias.asType match
        case '[EmptyTuple] => Nil
        case '[head *: tail] => TypeRepr.of[head] :: tupleElements(TypeRepr.of[tail], errorPos, errorMessage)
        case _ => report.errorAndAbort(errorMessage, errorPos)

    val parameterTypes = tupleElements(TypeRepr.of[Params])
    parameterTypes.foreach { tpe => tpe.asType match
      case '[ScalarParam[t]] if exactPrimitive(TypeRepr.of[t]) => ()
      case '[ScalarParam[t]] if exactLowPrecision(TypeRepr.of[t]) => report.errorAndAbort(lowPrecisionFlow, body)
      case '[BufferParam[t, mode]] if storageElement(TypeRepr.of[t]) &&
          (TypeRepr.of[mode] =:= TypeRepr.of[ReadOnly] || TypeRepr.of[mode] =:= TypeRepr.of[ReadWrite]) => ()
      case _ => report.errorAndAbort("ScalaKernel supports Int, Float, Double and Boolean scalar parameters and " +
        "Int, Float, Double, Boolean, Float16 and BFloat16 buffer parameters only", body)
    }

    def valueType[T: Type](using Quotes): Expr[CudaType[T]] =
      val result = Type.of[T] match
        case '[Int] => '{ I32 }
        case '[Float] => '{ F32 }
        case '[Double] => '{ F64 }
        case '[Boolean] => '{ Bool }
        case _ => report.errorAndAbort("ScalaKernel supports Int, Float, Double and Boolean values only", body)
      result.asExprOf[CudaType[T]]

    // Used only by buffer, shared and local array declarations, never by value paths.
    def storageType[T: Type](using Quotes): Expr[CudaType[T]] = Type.of[T] match
      case '[Float16] => '{ F16 }.asExprOf[CudaType[T]]
      case '[BFloat16] => '{ BF16 }.asExprOf[CudaType[T]]
      case _ => valueType[T]

    def span(position: Position)(using Quotes): Expr[SourceSpan] =
      '{ SourceSpan(${Expr(position.sourceFile.path)}, ${Expr(position.startLine + 1)},
        ${Expr(position.startColumn + 1)}, ${Expr(position.endLine + 1)}, ${Expr(position.endColumn + 1)}) }

    def position(term: Tree)(using Quotes): Expr[DslSourcePosition] = '{ DslSourcePosition(${span(term.pos)}) }

    sealed trait ScopedBinding
    final case class Binding(handle: Term, mutable: Boolean = false) extends ScopedBinding
    final case class TupleBinding(fields: List[Binding]) extends ScopedBinding
    final case class TraversalBinding(plan: TraversalPlan) extends ScopedBinding
    type Environment = Map[Symbol, ScopedBinding]
    enum TraversalOperation:
      case Mapping, Guard, Flattening
    final case class TraversalStage(input: Symbol, body: Term, environment: Environment,
        resultType: TypeRepr, operation: TraversalOperation)
    final case class TraversalPlan(from: Expr[DeviceExpr[Int]], until: Expr[DeviceExpr[Int]],
        stages: List[TraversalStage], elementType: TypeRepr)

    def invocation(term: Term): Option[(Select, List[List[Term]])] = unwrapped(term) match
      case Apply(function, arguments) => invocation(function).map { (selection, lists) => (selection, lists :+ arguments) }
      case TypeApply(function, _) => invocation(function)
      case selection: Select => Some((selection, Nil))
      case _ => None

    val arraySymbol = TypeRepr.of[ScalaKernel.DeviceArray[Any, ReadOnly]].typeSymbol
    val readMethods = arraySymbol.methodMember("apply")
    val writeMethods = arraySymbol.methodMember("update")
    val sharedSymbol = TypeRepr.of[ScalaKernel.DeviceSharedArray[Any]].typeSymbol
    val sharedReadMethods = sharedSymbol.methodMember("apply")
    val sharedWriteMethods = sharedSymbol.methodMember("update")
    val sharedArrayMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("sharedArray")
    val shared2Symbol = TypeRepr.of[ScalaKernel.DeviceSharedArray2D[Any]].typeSymbol
    val shared2ReadMethods = shared2Symbol.methodMember("apply")
    val shared2WriteMethods = shared2Symbol.methodMember("update")
    val sharedArray2DMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("sharedArray2D")
    val shared3Symbol = TypeRepr.of[ScalaKernel.DeviceSharedArray3D[Any]].typeSymbol
    val shared3ReadMethods = shared3Symbol.methodMember("apply")
    val shared3WriteMethods = shared3Symbol.methodMember("update")
    val sharedArray3DMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("sharedArray3D")
    val dynamicSymbol = TypeRepr.of[ScalaKernel.DeviceDynamicSharedArray[Any]].typeSymbol
    val dynamicReadMethods = dynamicSymbol.methodMember("apply")
    val dynamicWriteMethods = dynamicSymbol.methodMember("update")
    val dynamicSharedArrayMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("dynamicSharedArray")
    val barrierMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("barrier")
    val markerModule = Symbol.requiredModule("flight4s.frontend.ScalaKernel")
    val syncModule = Symbol.requiredModule("flight4s.frontend.ScalaKernel.sync")
    val blockSyncMethods = TypeRepr.of[ScalaKernel.sync.type].typeSymbol.methodMember("block")
    val blockAfterMethods = TypeRepr.of[ScalaKernel.sync.type].typeSymbol.methodMember("blockAfter")
    val warpSyncMethods = TypeRepr.of[ScalaKernel.sync.type].typeSymbol.methodMember("warp")
    val warpAfterMethods = TypeRepr.of[ScalaKernel.sync.type].typeSymbol.methodMember("warpAfter")
    val fullMaskSymbol = TypeRepr.of[ScalaKernel.sync.type].typeSymbol.fieldMember("fullMask")
    val warpReduceMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("warpReduceSum")
    val warpTreeMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("warpReduceTree")
    val warpShuffleMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("warpShuffle")
    val warpShuffleUpMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("warpShuffleUp")
    val warpShuffleDownMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("warpShuffleDown")
    val warpShuffleXorMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("warpShuffleXor")
    val deviceAtomicSymbol = TypeRepr.of[ScalaKernel.DeviceAtomic[Any]].typeSymbol
    val atomicAddMethods = deviceAtomicSymbol.methodMember("add")
    val atomicFetchMethods = deviceAtomicSymbol.methodMember("fetchAdd")
    val atomicMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("atomic")
    val scopedAtomicSymbol = TypeRepr.of[ScalaKernel.DeviceScopedAtomic[Any]].typeSymbol
    val scopedStoreMethods = scopedAtomicSymbol.methodMember("store")
    val scopedLoadMethods = scopedAtomicSymbol.methodMember("load")
    val scopedExchangeMethods = scopedAtomicSymbol.methodMember("exchange")
    val scopedFetchAddMethods = scopedAtomicSymbol.methodMember("fetchAdd")
    val scopedFetchSubMethods = scopedAtomicSymbol.methodMember("fetchSub")
    val scopedFetchMinMethods = scopedAtomicSymbol.methodMember("fetchMin")
    val scopedFetchMaxMethods = scopedAtomicSymbol.methodMember("fetchMax")
    val scopedFetchAndMethods = scopedAtomicSymbol.methodMember("fetchAnd")
    val scopedFetchOrMethods = scopedAtomicSymbol.methodMember("fetchOr")
    val scopedFetchXorMethods = scopedAtomicSymbol.methodMember("fetchXor")
    val scopedCompareExchangeMethods = scopedAtomicSymbol.methodMember("compareExchange")
    val scopedIntegralFetchMethods = scopedFetchMinMethods ++ scopedFetchMaxMethods ++
      scopedFetchAndMethods ++ scopedFetchOrMethods ++ scopedFetchXorMethods
    val scopedResultMethods = scopedLoadMethods ++ scopedExchangeMethods ++ scopedFetchAddMethods ++
      scopedFetchSubMethods ++ scopedIntegralFetchMethods ++ scopedCompareExchangeMethods
    val atomicDeviceMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("atomicDevice")
    val atomicBlockMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("atomicBlock")
    val memoryOrderModule = Symbol.requiredModule("flight4s.core.ir.MemoryOrder")
    val deviceMathMethods = Vector("exp", "log", "sqrt", "rsqrt", "tanh").map { name =>
      name -> TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember(name)
    }
    val wideningMethods = Vector(TypeRepr.of[Float16] -> "f16ToF32", TypeRepr.of[BFloat16] -> "bf16ToF32").map {
      (element, name) => element -> TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember(name)
    }
    val narrowingMethods = Vector(TypeRepr.of[Float16] -> "f32ToF16", TypeRepr.of[BFloat16] -> "f32ToBF16").map {
      (element, name) => element -> TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember(name)
    }
    val localStorageSymbol = TypeRepr.of[ScalaKernel.DeviceLocalArray[Any]].typeSymbol
    val localReadMethods = localStorageSymbol.methodMember("apply")
    val localWriteMethods = localStorageSymbol.methodMember("update")
    val localArrayDeclarationMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("localArray")
    val blockReductionSymbol = TypeRepr.of[ScalaKernel.DeviceBlockReduction[Any]].typeSymbol
    val blockSumMethods = blockReductionSymbol.methodMember("sum")
    val blockTreeMethods = blockReductionSymbol.methodMember("reduceTree")
    val blockReductionMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("blockReduction")

    def syncReceiver(term: Term): Boolean = unwrapped(term) match
      case reference: Ident => reference.symbol == syncModule
      case selection: Select => selection.symbol == syncModule && selection.qualifier.symbol == markerModule
      case _ => false

    // Masks stay compile-time constants; dynamic or host-computed participation is a separate contract.
    def warpMaskBits(term: Term)(using Quotes): (Int, Position) =
      def reject(position: Position): Nothing = report.errorAndAbort(
        "ScalaKernel warp masks must be compile-time constant Int values; dynamic or host-computed masks are not supported yet", position)
      def admitted(bits: Int, position: Position): (Int, Position) =
        if bits == 0 then report.errorAndAbort("ScalaKernel warp masks must name at least one participating lane", position)
        (bits, position)
      // Inline-val references keep their constant in the type, not as a literal tree.
      def libraryConstant(reference: Term): (Int, Position) = reference.tpe.widenTermRefByName.dealias match
        case ConstantType(IntConstant(bits)) => admitted(bits, reference.pos)
        case _ => reject(reference.pos)
      unwrapped(term) match
        case mask @ Literal(IntConstant(bits)) => admitted(bits, mask.pos)
        case reference: Ident if reference.symbol == fullMaskSymbol => libraryConstant(reference)
        case selection: Select if selection.symbol == fullMaskSymbol && syncReceiver(selection.qualifier) => libraryConstant(selection)
        case other => reject(other.pos)

    def warpMask(term: Term)(using Quotes): Expr[DeviceExpr[UInt]] =
      val (bits, maskPosition) = warpMaskBits(term)
      '{ flight4s.core.ir.Literal(UInt.fromBits(${Expr(bits)}), U32, ${span(maskPosition)}) }

    // Imported markers are Idents; qualified calls must not erase an effectful receiver.
    def markerArguments(term: Term, methods: List[Symbol],
        receiver: Term => Boolean = _.symbol == markerModule): Option[List[List[Term]]] = unwrapped(term) match
      case Apply(function, arguments) => markerArguments(function, methods, receiver).map(_ :+ arguments)
      case TypeApply(function, _) => markerArguments(function, methods, receiver)
      case reference: Ident if methods.contains(reference.symbol) => Some(Nil)
      case selection: Select if methods.contains(selection.symbol) && receiver(selection.qualifier) => Some(Nil)
      case _ => None

    def conversionArguments(term: Term, table: Vector[(TypeRepr, List[Symbol])]): Option[(TypeRepr, Term)] =
      table.iterator.flatMap { (element, methods) =>
        markerArguments(term, methods).collect { case List(List(value)) => (element, value) }
      }.nextOption()

    // Diagnostics only: finds a 16-bit term outside a widening marker, which validates its own argument.
    def strayLowPrecision(term: Term): Boolean =
      val search = new TreeAccumulator[Boolean]:
        def foldTree(found: Boolean, tree: Tree)(owner: Symbol): Boolean =
          if found then true
          else tree match
            case candidate: Term if conversionArguments(candidate, wideningMethods).isDefined => false
            case candidate: Term if lowPrecision(candidate.tpe) => true
            case _ => foldOverTree(found, tree)(owner)
      search.foldTree(false, term)(Symbol.spliceOwner)

    val rangeForeachMethods = TypeRepr.of[scala.collection.immutable.Range].typeSymbol.methodMember("foreach")
    val filteredRangeType = TypeRepr.of[scala.collection.WithFilter[Int, Iterable]]
    val filteredForeachMethods = filteredRangeType.typeSymbol.methodMember("foreach")
    val withFilterMethods = TypeRepr.of[scala.collection.immutable.Range].typeSymbol.methodMember("withFilter") ++
      filteredRangeType.typeSymbol.methodMember("withFilter")
    val untilMethods = TypeRepr.of[scala.runtime.RichInt].typeSymbol.methodMember("until")
    val intWrapperMethods = Symbol.requiredModule("scala.Predef").methodMember("intWrapper")
    val deviceRangeMethods = TypeRepr.of[ScalaKernel.type].typeSymbol.methodMember("deviceRange")
    val traversalSymbol = TypeRepr.of[ScalaKernel.DeviceTraversal[Int]].typeSymbol
    val traversalMapMethods = traversalSymbol.methodMember("map")
    val traversalFlatMapMethods = traversalSymbol.methodMember("flatMap")
    val traversalGuardMethods = traversalSymbol.methodMember("withFilter")
    val traversalForeachMethods = traversalSymbol.methodMember("foreach")
    val traversalFoldMethods = traversalSymbol.methodMember("foldLeft")
    val tupleConstructors = (1 to 22).flatMap(arity =>
      Symbol.requiredModule(s"scala.Tuple$arity").methodMember("apply")).toSet
    val namedTupleModule = Symbol.requiredModule("scala.NamedTuple")
    val namedTupleBuildMethods = namedTupleModule.methodMember("build")
    val namedTupleApplyMethods = namedTupleModule.methodMember("apply")
    val intrinsicSymbols = List(
      TypeRepr.of[ScalaKernel.threadIdx.type], TypeRepr.of[ScalaKernel.blockIdx.type],
      TypeRepr.of[ScalaKernel.blockDim.type], TypeRepr.of[ScalaKernel.gridDim.type])
      .flatMap(tpe => List("x", "y", "z").flatMap(axis =>
        tpe.typeSymbol.methodMember(axis).map(_ -> s"${tpe.typeSymbol.name.stripSuffix("$")}.$axis"))).toMap

    def parameterReference(term: Term): Boolean = unwrapped(term) match
      case reference: Ref => reference.symbol == parameter
      // The typer narrows match-type tuples before selecting their elements.
      case TypeApply(Select(reference: Ref, "$asInstanceOf$"), List(tpt)) =>
        reference.symbol == parameter && tpt.tpe =:= TypeRepr.of[ScalaKernel.DeviceBindingsOf[Params]]
      case _ => false

    def binding(term: Term, env: Environment, bindings: Expr[Params])(using Quotes): Option[Binding] = unwrapped(term) match
      case reference: Ident => env.get(reference.symbol).collect { case bound: Binding => bound }
      // Named fields expand to the standard NamedTuple.apply with a literal index.
      case Inlined(Some(call: Term), List(_: ValDef, receiver: ValDef), _) if invocation(call).exists { (selection, _) =>
          namedTupleApplyMethods.contains(selection.symbol) && selection.qualifier.symbol == namedTupleModule
        } => invocation(call) match
        case Some((_, List(List(_), List(Literal(IntConstant(index)))))) => receiver.rhs.map(unwrapped) match
          // Inline call traces keep old symbols; the proxy RHS retains the current lexical owner.
          case Some(TypeApply(Select(reference: Ident, "$asInstanceOf$"), List(_))) =>
            env.get(reference.symbol).collect { case tuple: TupleBinding => tuple }.flatMap(_.fields.lift(index))
          case _ => None
        case _ => None
      case selection @ Select(reference: Ident, name) if name.matches("_[1-9][0-9]*") &&
          selection.symbol.owner.fullName.startsWith("scala.Tuple") &&
          env.get(reference.symbol).exists(_.isInstanceOf[TupleBinding]) => env.get(reference.symbol) match
        case Some(TupleBinding(fields)) => fields.lift(name.drop(1).toInt - 1)
        case _ => None
      case selection @ Select(qualifier, name) if parameterReference(qualifier) &&
          name.matches("_[1-9][0-9]*") && selection.symbol.owner.fullName.startsWith("scala.Tuple") =>
        val index = name.drop(1).toInt - 1
        if index >= parameterTypes.size then report.errorAndAbort("invalid kernel parameter index", selection.pos)
        parameterTypes(index).asType match
          case '[p] => Some(Binding('{ $bindings.productElement(${Expr(index)}).asInstanceOf[p] }.asTerm))
      // Tupled lambdas use the standard library's inlined Tuple.apply(index).
      case Inlined(Some(call: Term), List(alias: ValDef), _) => invocation(call) match
        case Some((selection, List(List(Literal(IntConstant(index)))))) if
            selection.symbol.owner.fullName == "scala.Tuple" && selection.name == "apply" =>
          alias.rhs.map(unwrapped) match
            case Some(reference: Ident) if env.get(reference.symbol).exists(_.isInstanceOf[TupleBinding]) =>
              env(reference.symbol).asInstanceOf[TupleBinding].fields.lift(index)
            case Some(rhs) if parameterReference(rhs) && index >= 0 && index < parameterTypes.size =>
              parameterTypes(index).asType match
                case '[p] => Some(Binding('{ $bindings.productElement(${Expr(index)}).asInstanceOf[p] }.asTerm))
            case _ => None
        case _ => None
      case _ => None

    def readBinding[T: Type](bound: Binding, location: Expr[SourceSpan])(using Quotes): Expr[DeviceExpr[T]] =
      bound.handle.tpe.widen.asType match
        case '[LocalVariable[t]] =>
          val handle = bound.handle.asExprOf[LocalVariable[T]]
          '{ Load($handle, $location) }
        case '[ScalarParam[t]] => bound.handle.asExprOf[DeviceExpr[T]]
        case '[DeviceExpr[t]] => bound.handle.asExprOf[DeviceExpr[T]]
        case _ => report.errorAndAbort("a device buffer is not a scalar value", body)

    def elementTypes(tpe: TypeRepr, source: Term): List[TypeRepr] =
      val tupleMessage =
        "ScalaKernel traversal callbacks require pure primitive results or flat nonempty primitive tuples of at most 22 fields"
      if primitive(tpe) then List(tpe.widen.dealias)
      else if carriesLowPrecision(tpe) then report.errorAndAbort(lowPrecisionFlow, source.pos)
      else if tupleValueType(tpe) <:< TypeRepr.of[Tuple] then
        val fields = tupleElements(tupleValueType(tpe), source.pos, tupleMessage)
        tpe.widen.dealias match
          case AppliedType(constructor, List(names, _)) if constructor.typeSymbol == namedTupleSymbol =>
            val nameTypes = tupleElements(names, source.pos,
              "ScalaKernel named tuple labels must be unique literal strings matching the field count")
            val labels = nameTypes.collect { case ConstantType(StringConstant(name)) => name }
            if labels.size != nameTypes.size || labels.size != fields.size || labels.distinct.size != labels.size then
              report.errorAndAbort("ScalaKernel named tuple labels must be unique literal strings matching the field count", source.pos)
          case _ => ()
        if fields.nonEmpty && fields.size <= 22 && fields.forall(primitive) then fields.map(_.widen.dealias)
        else report.errorAndAbort(tupleMessage, source.pos)
      else report.errorAndAbort(tupleMessage, source.pos)

    def placeholderElement(tpe: TypeRepr, source: Term)(using Quotes): ScopedBinding =
      val fields = elementTypes(tpe, source).map { field => field.asType match
        case '[t] => Binding('{ Intrinsic("traversal_callback", ${valueType[t]}, ${span(source.pos)}): DeviceExpr[t] }.asTerm)
      }
      if primitive(tpe) then fields.head else TupleBinding(fields)

    def callbackBody(term: Term, env: Environment, bindings: Expr[Params])(using Quotes): (Term, Environment) =
      unwrapped(term) match
        case Block(pending, result) if pending.nonEmpty =>
          // Auto-tupling introduces immutable field projections before a pure callback body.
          val projections = pending.foldLeft(Option(env)) { (current, statement) =>
            for
              scope <- current
              value <- statement match
                case value: ValDef if !value.symbol.flags.is(Flags.Mutable) && !value.symbol.flags.is(Flags.Lazy) => Some(value)
                case _ => None
              rhs <- value.rhs
              bound <- binding(rhs, scope, bindings)
              if primitive(value.tpt.tpe.widen.dealias)
              if scope.values.exists {
                case TupleBinding(fields) => fields.contains(bound)
                case _ => false
              }
            yield scope.updated(value.symbol, bound)
          }
          projections.map(result -> _).getOrElse(term -> env)
        case _ => term -> env

    def elementValues(term: Term, tpe: TypeRepr, env: Environment, bindings: Expr[Params])(
        using Quotes): List[(TypeRepr, Term)] =
      val source = unwrapped(term)
      val types = elementTypes(tpe, source)
      val (translated, current) = callbackBody(source, env, bindings)
      if primitive(tpe) then
        val widened = tpe.widen.dealias
        widened.asType match
          case '[t] => List(widened -> expression[t](translated, current, bindings).asTerm)
      else
        val existing = unwrapped(translated) match
          case reference: Ident => current.get(reference.symbol).collect { case tuple: TupleBinding => tuple }
          case _ => None
        existing match
          case Some(tuple) => types.zip(tuple.fields).map { (field, bound) => field.asType match
            case '[t] => field -> readBinding[t](bound, span(source.pos)).asTerm
          }
          case None =>
            // Inspect only the known library build call, never arbitrary inline expansion bodies.
            val constructor = unwrapped(translated) match
              case Inlined(Some(call: Term), List(_: ValDef, _: ValDef, values: ValDef), _) => invocation(call) match
                case Some((selection, List(Nil, List(_)))) if
                    namedTupleBuildMethods.contains(selection.symbol) && selection.qualifier.symbol == namedTupleModule =>
                  values.rhs.getOrElse(translated)
                case _ => translated
              case _ => translated
            invocation(constructor) match
              case Some((selection, List(arguments))) if
                  tupleConstructors.contains(selection.symbol) && isPureModuleChain(selection.qualifier) &&
                    arguments.size == types.size =>
                types.zip(arguments).map { (field, argument) => field.asType match
                  case '[t] => field -> expression[t](argument, current, bindings).asTerm
                }
              case _ => report.errorAndAbort("ScalaKernel tuple values require a direct standard tuple constructor or an existing tuple binding", source.pos)

    def snapshotElement(term: Term, tpe: TypeRepr, env: Environment, bindings: Expr[Params],
        builder: Expr[CudaDsl.BlockBuilder])(consume: Quotes ?=> ScopedBinding => Expr[Unit])(
        using Quotes): Expr[Unit] =
      def next(pending: List[(TypeRepr, Term)], fields: List[Binding])(using Quotes): Expr[Unit] = pending match
        case Nil => consume(if primitive(tpe) then fields.head else TupleBinding(fields))
        case (field, value) :: tail => field.asType match
          case '[t] =>
            val initial = value.asExprOf[DeviceExpr[t]]
            '{
              val handle = CudaDsl.local($initial)(using ${valueType[t]}, $builder, ${position(term)})
              ${next(tail, fields :+ Binding('handle.asTerm))}
            }
      // Snapshot fields left to right before guards or terminal stores can observe them.
      next(elementValues(term, tpe, env, bindings), Nil)

    def expression[T: Type](term: Term, env: Environment, bindings: Expr[Params])(using Quotes): Expr[DeviceExpr[T]] =
      val source = unwrapped(term)
      val sourceType = source.tpe.widen.dealias
      if !(sourceType <:< TypeRepr.of[T]) || !primitive(TypeRepr.of[T]) then
        if lowPrecision(sourceType) || lowPrecision(TypeRepr.of[T]) || strayLowPrecision(source) then
          report.errorAndAbort(lowPrecisionFlow, source.pos)
        report.errorAndAbort("ScalaKernel requires matching primitive operand types; numeric conversions are not supported yet", source.pos)
      val location = span(source.pos)
      val cudaType = valueType[T]
      binding(source, env, bindings) match
        case Some(bound) => readBinding[T](bound, location)
        case None => source match
          case _: Block => report.errorAndAbort(
            "ScalaKernel expression blocks are not supported yet; branches must remain pure", source.pos)
          case Literal(constant) =>
            val literal = Literal(constant).asExprOf[T]
            '{ flight4s.core.ir.Literal($literal, $cudaType, $location) }
          case conditional: If =>
            val condition = expression[Boolean](conditional.cond, env, bindings)
            val yes = expression[T](conditional.thenp, env, bindings)
            val no = expression[T](conditional.elsep, env, bindings)
            '{ Conditional($condition, $yes, $no, $cudaType, $location) }
          case _ if deviceMathArguments(source).isDefined =>
            val (operator, valueTerm) = deviceMathArguments(source).get
            val instance = floatingMathInstance[T](source.pos)
            val operand = expression[T](valueTerm, env, bindings)
            operator match
              case "exp" => '{ CudaDsl.exp[T]($operand)(using $instance, ${position(source)}) }
              case "log" => '{ CudaDsl.log[T]($operand)(using $instance, ${position(source)}) }
              case "sqrt" => '{ CudaDsl.sqrt[T]($operand)(using $instance, ${position(source)}) }
              case "rsqrt" => '{ CudaDsl.rsqrt[T]($operand)(using $instance, ${position(source)}) }
              case _ => '{ CudaDsl.tanh[T]($operand)(using $instance, ${position(source)}) }
          case _ if conversionArguments(source, wideningMethods).isDefined =>
            val (element, argument) = conversionArguments(source, wideningMethods).get
            val widened = element.asType match
              case '[Float16] =>
                '{ CudaDsl.convert.f16ToF32(${elementRead[Float16](argument, env, bindings)})(using ${position(source)}) }
              case '[BFloat16] =>
                '{ CudaDsl.convert.bf16ToF32(${elementRead[BFloat16](argument, env, bindings)})(using ${position(source)}) }
              case _ => report.errorAndAbort(lowPrecisionFlow, source.pos)
            widened.asExprOf[DeviceExpr[T]]
          case _ if markerArguments(source, warpReduceMethods).isDefined ||
              markerArguments(source, warpTreeMethods).isDefined =>
            report.errorAndAbort("ScalaKernel warp reductions must directly initialize a primitive val or var; embedded reductions are not supported yet", source.pos)
          case _ if invocation(source).exists((selection, _) =>
              blockSumMethods.contains(selection.symbol) || blockTreeMethods.contains(selection.symbol)) =>
            report.errorAndAbort("ScalaKernel block reductions must directly initialize a primitive val or var; embedded reductions are not supported yet", source.pos)
          case _ if markerArguments(source, warpShuffleMethods).isDefined ||
              markerArguments(source, warpShuffleUpMethods).isDefined ||
              markerArguments(source, warpShuffleDownMethods).isDefined ||
              markerArguments(source, warpShuffleXorMethods).isDefined =>
            report.errorAndAbort("ScalaKernel warp shuffles must directly initialize a primitive val or var; embedded shuffles are not supported yet", source.pos)
          case _ if invocation(source).exists((selection, _) => atomicFetchMethods.contains(selection.symbol) ||
              scopedResultMethods.contains(selection.symbol)) =>
            report.errorAndAbort("ScalaKernel atomic results must directly initialize a primitive val or var; embedded atomics are not supported yet", source.pos)
          case _ => invocation(source) match
            case Some((selection, _)) if traversalFoldMethods.contains(selection.symbol) =>
              report.errorAndAbort("ScalaKernel foldLeft must directly initialize a primitive val or var, or an immutable tuple val; embedded folds are not supported yet", source.pos)
            case Some((selection, Nil)) if intrinsicSymbols.contains(selection.symbol) && isPureModuleChain(selection.qualifier) =>
              '{ Intrinsic(${Expr(intrinsicSymbols(selection.symbol))}, I32, $location) }.asExprOf[DeviceExpr[T]]
            case Some((selection, List(List(index)))) if readMethods.contains(selection.symbol) =>
              val array = binding(selection.qualifier, env, bindings).getOrElse(
                report.errorAndAbort("device array access must reference a kernel parameter", selection.pos))
              val offset = expression[Int](index, env, bindings)
              array.handle.tpe.widen.asType match
                case '[BufferParam[t, mode]] =>
                  val handle = array.handle.asExprOf[BufferParam[T, mode]]
                  '{ Load(BufferElement[T, mode]($handle.name, $offset, $cudaType, $location), $location) }
                case _ => report.errorAndAbort("device array access must reference a buffer parameter", selection.pos)
            case Some((selection, List(List(index)))) if sharedReadMethods.contains(selection.symbol) ||
                dynamicReadMethods.contains(selection.symbol) =>
              val array = binding(selection.qualifier, env, bindings).getOrElse(
                report.errorAndAbort("shared array reads must reference a declared shared array or immutable alias", selection.pos))
              array.handle.tpe.widen.asType match
                case '[SharedArray[t, Rank1]] =>
                  val handle = array.handle.asExprOf[SharedArray[T, Rank1]]
                  val offset = expression[Int](index, env, bindings)
                  '{ Load(SharedElement($handle.name, Vector($offset), $cudaType, $location), $location) }
                case _ => report.errorAndAbort("shared array reads require shared storage", selection.pos)
            case Some((selection, List(List(index)))) if localReadMethods.contains(selection.symbol) =>
              val array = binding(selection.qualifier, env, bindings).getOrElse(
                report.errorAndAbort("ScalaKernel local array accesses must reference a declared local array or immutable alias", selection.pos))
              array.handle.tpe.widen.asType match
                case '[LocalArray[t]] =>
                  val handle = array.handle.asExprOf[LocalArray[T]]
                  val offset = expression[Int](index, env, bindings)
                  '{ Load(LocalArrayElement($handle.name, $offset, $cudaType, $location), $location) }
                case _ => report.errorAndAbort("ScalaKernel local array accesses require local storage", selection.pos)
            case Some((selection, List(List(row, column)))) if shared2ReadMethods.contains(selection.symbol) =>
              val array = binding(selection.qualifier, env, bindings).getOrElse(
                report.errorAndAbort("shared array reads must reference a declared shared array or immutable alias", selection.pos))
              array.handle.tpe.widen.asType match
                case '[SharedArray[t, Rank2]] =>
                  val handle = array.handle.asExprOf[SharedArray[T, Rank2]]
                  val rowOffset = expression[Int](row, env, bindings)
                  val columnOffset = expression[Int](column, env, bindings)
                  '{ Load(SharedElement($handle.name, Vector($rowOffset, $columnOffset), $cudaType, $location), $location) }
                case _ => report.errorAndAbort("shared array reads require shared storage", selection.pos)
            case Some((selection, List(List(layer, row, column)))) if shared3ReadMethods.contains(selection.symbol) =>
              val array = binding(selection.qualifier, env, bindings).getOrElse(
                report.errorAndAbort("shared array reads must reference a declared shared array or immutable alias", selection.pos))
              array.handle.tpe.widen.asType match
                case '[SharedArray[t, Rank3]] =>
                  val handle = array.handle.asExprOf[SharedArray[T, Rank3]]
                  val layerOffset = expression[Int](layer, env, bindings)
                  val rowOffset = expression[Int](row, env, bindings)
                  val columnOffset = expression[Int](column, env, bindings)
                  '{ Load(SharedElement($handle.name, Vector($layerOffset, $rowOffset, $columnOffset), $cudaType, $location), $location) }
                case _ => report.errorAndAbort("shared array reads require shared storage", selection.pos)
            case Some((selection, arguments)) if
                Set("scala.Int", "scala.Float", "scala.Double", "scala.Boolean", "scala.Any").contains(selection.symbol.owner.fullName) =>
              primitiveOperation[T](selection, arguments.flatten, source, env, bindings)
            case _ =>
              if strayLowPrecision(source) then report.errorAndAbort(lowPrecisionFlow, source.pos)
              report.errorAndAbort(
                s"ScalaKernel does not translate this expression, host/helper calls or captures: ${source.show}", source.pos)

    // Builds the place from the handle's own element type; anything but a direct element read fails closed.
    def elementRead[E: Type](term: Term, env: Environment, bindings: Expr[Params])(using Quotes): Expr[DeviceExpr[E]] =
      val source = unwrapped(term)
      val location = span(source.pos)
      def matching(element: TypeRepr): Boolean = element =:= TypeRepr.of[E]
      invocation(source) match
        case Some((selection, List(List(index)))) if readMethods.contains(selection.symbol) =>
          val array = binding(selection.qualifier, env, bindings).getOrElse(
            report.errorAndAbort("device array access must reference a kernel parameter", selection.pos))
          array.handle.tpe.widen.asType match
            case '[BufferParam[t, mode]] if matching(TypeRepr.of[t]) =>
              val handle = array.handle.asExprOf[BufferParam[E, mode]]
              val offset = expression[Int](index, env, bindings)
              '{ Load(BufferElement[E, mode]($handle.name, $offset, $handle.valueType, $location), $location) }
            case _ => report.errorAndAbort(lowPrecisionFlow, source.pos)
        case Some((selection, List(List(index)))) if sharedReadMethods.contains(selection.symbol) ||
            dynamicReadMethods.contains(selection.symbol) =>
          val array = binding(selection.qualifier, env, bindings).getOrElse(
            report.errorAndAbort("shared array reads must reference a declared shared array or immutable alias", selection.pos))
          array.handle.tpe.widen.asType match
            case '[SharedArray[t, Rank1]] if matching(TypeRepr.of[t]) =>
              val handle = array.handle.asExprOf[SharedArray[E, Rank1]]
              val offset = expression[Int](index, env, bindings)
              '{ Load(SharedElement($handle.name, Vector($offset), $handle.valueType, $location), $location) }
            case _ => report.errorAndAbort(lowPrecisionFlow, source.pos)
        case Some((selection, List(List(index)))) if localReadMethods.contains(selection.symbol) =>
          val array = binding(selection.qualifier, env, bindings).getOrElse(
            report.errorAndAbort("ScalaKernel local array accesses must reference a declared local array or immutable alias", selection.pos))
          array.handle.tpe.widen.asType match
            case '[LocalArray[t]] if matching(TypeRepr.of[t]) =>
              val handle = array.handle.asExprOf[LocalArray[E]]
              val offset = expression[Int](index, env, bindings)
              '{ Load(LocalArrayElement($handle.name, $offset, $handle.valueType, $location), $location) }
            case _ => report.errorAndAbort(lowPrecisionFlow, source.pos)
        case Some((selection, List(List(row, column)))) if shared2ReadMethods.contains(selection.symbol) =>
          val array = binding(selection.qualifier, env, bindings).getOrElse(
            report.errorAndAbort("shared array reads must reference a declared shared array or immutable alias", selection.pos))
          array.handle.tpe.widen.asType match
            case '[SharedArray[t, Rank2]] if matching(TypeRepr.of[t]) =>
              val handle = array.handle.asExprOf[SharedArray[E, Rank2]]
              val rowOffset = expression[Int](row, env, bindings)
              val columnOffset = expression[Int](column, env, bindings)
              '{ Load(SharedElement($handle.name, Vector($rowOffset, $columnOffset), $handle.valueType, $location), $location) }
            case _ => report.errorAndAbort(lowPrecisionFlow, source.pos)
        case Some((selection, List(List(layer, row, column)))) if shared3ReadMethods.contains(selection.symbol) =>
          val array = binding(selection.qualifier, env, bindings).getOrElse(
            report.errorAndAbort("shared array reads must reference a declared shared array or immutable alias", selection.pos))
          array.handle.tpe.widen.asType match
            case '[SharedArray[t, Rank3]] if matching(TypeRepr.of[t]) =>
              val handle = array.handle.asExprOf[SharedArray[E, Rank3]]
              val layerOffset = expression[Int](layer, env, bindings)
              val rowOffset = expression[Int](row, env, bindings)
              val columnOffset = expression[Int](column, env, bindings)
              '{ Load(SharedElement($handle.name, Vector($layerOffset, $rowOffset, $columnOffset), $handle.valueType, $location), $location) }
            case _ => report.errorAndAbort(lowPrecisionFlow, source.pos)
        case _ => report.errorAndAbort(lowPrecisionFlow, source.pos)

    // A 16-bit element accepts only its own narrowing marker; the marker is matched before anything is translated.
    def storedValue[t: Type](value: Term, env: Environment, bindings: Expr[Params])(using Quotes): Expr[DeviceExpr[t]] =
      if !lowPrecision(TypeRepr.of[t]) then expression[t](value, env, bindings)
      else
        val source = unwrapped(value)
        conversionArguments(source, narrowingMethods) match
          case Some((element, argument)) if element =:= TypeRepr.of[t] =>
            val narrowed = element.asType match
              case '[Float16] => '{ CudaDsl.convert.f32ToF16(${expression[Float](argument, env, bindings)},
                RoundingMode.NearestEven)(using ${position(source)}) }
              case '[BFloat16] => '{ CudaDsl.convert.f32ToBF16(${expression[Float](argument, env, bindings)},
                RoundingMode.NearestEven)(using ${position(source)}) }
              case _ => report.errorAndAbort(lowPrecisionFlow, source.pos)
            narrowed.asExprOf[DeviceExpr[t]]
          case _ => report.errorAndAbort(lowPrecisionFlow, source.pos)

    def primitiveOperation[T: Type](selection: Select, arguments: List[Term], source: Term,
        env: Environment, bindings: Expr[Params])(using Quotes): Expr[DeviceExpr[T]] =
      val location = span(source.pos)
      val operandType = selection.qualifier.tpe.widen.dealias
      if lowPrecision(operandType) || arguments.exists(arg => lowPrecision(arg.tpe)) then
        report.errorAndAbort(lowPrecisionFlow, source.pos)
      val numeric = !(operandType =:= TypeRepr.of[Boolean])
      val arithmetic = Map("+" -> BinaryOperator.Add, "-" -> BinaryOperator.Subtract,
        "*" -> BinaryOperator.Multiply, "/" -> BinaryOperator.Divide, "%" -> BinaryOperator.Remainder,
        "&" -> BinaryOperator.BitAnd, "|" -> BinaryOperator.BitOr, "^" -> BinaryOperator.BitXor)
      val comparisons = Map("<" -> ComparisonOperator.LessThan, "<=" -> ComparisonOperator.LessThanOrEqual,
        ">" -> ComparisonOperator.GreaterThan, ">=" -> ComparisonOperator.GreaterThanOrEqual,
        "==" -> ComparisonOperator.Equal, "!=" -> ComparisonOperator.NotEqual)
      val operation = selection.name
      if arithmetic.contains(operation) && numeric && arguments.size == 1 &&
          (!Set("%", "&", "|", "^").contains(operation) || operandType =:= TypeRepr.of[Int]) then
        val left = expression[T](selection.qualifier, env, bindings)
        val right = expression[T](arguments.head, env, bindings)
        val operator = arithmetic(operation) match
          case BinaryOperator.Add => '{ BinaryOperator.Add }
          case BinaryOperator.Subtract => '{ BinaryOperator.Subtract }
          case BinaryOperator.Multiply => '{ BinaryOperator.Multiply }
          case BinaryOperator.Divide => '{ BinaryOperator.Divide }
          case BinaryOperator.Remainder => '{ BinaryOperator.Remainder }
          case BinaryOperator.BitAnd => '{ BinaryOperator.BitAnd }
          case BinaryOperator.BitOr => '{ BinaryOperator.BitOr }
          case BinaryOperator.BitXor => '{ BinaryOperator.BitXor }
        '{ Binary($operator, $left, $right, ${valueType[T]}, $location) }
      else if comparisons.contains(operation) && arguments.size == 1 &&
          (numeric || Set("==", "!=").contains(operation)) then
        operandType.asType match
          case '[t] =>
            val left = expression[t](selection.qualifier, env, bindings)
            val right = expression[t](arguments.head, env, bindings)
            val operator = comparisons(operation) match
              case ComparisonOperator.LessThan => '{ ComparisonOperator.LessThan }
              case ComparisonOperator.LessThanOrEqual => '{ ComparisonOperator.LessThanOrEqual }
              case ComparisonOperator.GreaterThan => '{ ComparisonOperator.GreaterThan }
              case ComparisonOperator.GreaterThanOrEqual => '{ ComparisonOperator.GreaterThanOrEqual }
              case ComparisonOperator.Equal => '{ ComparisonOperator.Equal }
              case ComparisonOperator.NotEqual => '{ ComparisonOperator.NotEqual }
            '{ Compare($operator, $left, $right, ${valueType[t]}, $location) }.asExprOf[DeviceExpr[T]]
      else if Set("&&", "||", "unary_!").contains(operation) && operandType =:= TypeRepr.of[Boolean] &&
          arguments.size == (if operation == "unary_!" then 0 else 1) then
        val left = expression[Boolean](selection.qualifier, env, bindings)
        val no = '{ flight4s.core.ir.Literal(false, Bool, $location): DeviceExpr[Boolean] }
        val yes = '{ flight4s.core.ir.Literal(true, Bool, $location): DeviceExpr[Boolean] }
        val result = operation match
          case "&&" => '{ Conditional($left, ${expression[Boolean](arguments.head, env, bindings)}, $no, Bool, $location) }
          case "||" => '{ Conditional($left, $yes, ${expression[Boolean](arguments.head, env, bindings)}, Bool, $location) }
          case _ => '{ Conditional($left, $no, $yes, Bool, $location) }
        result.asExprOf[DeviceExpr[T]]
      else if Set("<<", ">>", ">>>").contains(operation) && operandType =:= TypeRepr.of[Int] &&
          arguments.size == 1 && arguments.head.tpe.widen.dealias =:= TypeRepr.of[Int] then
        val bits = expression[Int](selection.qualifier, env, bindings)
        val distance = expression[Int](arguments.head, env, bindings)
        val operator = operation match
          case "<<" => '{ SignedShiftOperator.Left }
          case ">>" => '{ SignedShiftOperator.ArithmeticRight }
          case _ => '{ SignedShiftOperator.LogicalRight }
        '{ SignedShift($operator, $bits, $distance, $location) }.asExprOf[DeviceExpr[T]]
      else if operation == "unary_~" && operandType =:= TypeRepr.of[Int] && arguments.isEmpty then
        // Matches the explicit DSL complement: XOR with the type's all-bits-set literal.
        val operand = expression[T](selection.qualifier, env, bindings)
        val allBits = '{ flight4s.core.ir.Literal(-1, I32, $location) }
        '{ Binary(BinaryOperator.BitXor, $operand, ${allBits.asExprOf[DeviceExpr[T]]}, ${valueType[T]}, $location) }
      else if Set("unary_-", "unary_+").contains(operation) && numeric && arguments.isEmpty then
        val operand = expression[T](selection.qualifier, env, bindings)
        if operation == "unary_+" then operand
        else Type.of[T] match
          // Multiplying by -1 is an exact IEEE sign flip, including signed zeros and NaN.
          case '[Float] =>
            val flip = '{ flight4s.core.ir.Literal(-1.0f, F32, $location) }
            '{ Binary(BinaryOperator.Multiply, ${flip.asExprOf[DeviceExpr[T]]}, $operand, ${valueType[T]}, $location) }
          case '[Double] =>
            val flip = '{ flight4s.core.ir.Literal(-1.0, F64, $location) }
            '{ Binary(BinaryOperator.Multiply, ${flip.asExprOf[DeviceExpr[T]]}, $operand, ${valueType[T]}, $location) }
          case _ =>
            val zero = '{ flight4s.core.ir.Literal(0, I32, $location) }
            '{ Binary(BinaryOperator.Subtract, ${zero.asExprOf[DeviceExpr[T]]}, $operand, ${valueType[T]}, $location) }
      // Only the conversions whose NearestEven defaults reproduce JVM semantics exactly.
      else if operation == "toDouble" && arguments.isEmpty && TypeRepr.of[T] =:= TypeRepr.of[Double] &&
          (operandType =:= TypeRepr.of[Int] || operandType =:= TypeRepr.of[Float]) then
        val staged =
          if operandType =:= TypeRepr.of[Int] then
            '{ CudaDsl.convert.i32ToF64(${expression[Int](selection.qualifier, env, bindings)})(using ${position(source)}) }
          else
            '{ CudaDsl.convert.f32ToF64(${expression[Float](selection.qualifier, env, bindings)})(using ${position(source)}) }
        staged.asExprOf[DeviceExpr[T]]
      else if operation == "toFloat" && arguments.isEmpty && TypeRepr.of[T] =:= TypeRepr.of[Float] &&
          (operandType =:= TypeRepr.of[Int] || operandType =:= TypeRepr.of[Double]) then
        val staged =
          if operandType =:= TypeRepr.of[Int] then
            '{ CudaDsl.convert.i32ToF32(${expression[Int](selection.qualifier, env, bindings)},
                RoundingMode.NearestEven)(using ${position(source)}) }
          else
            '{ CudaDsl.convert.f64ToF32(${expression[Double](selection.qualifier, env, bindings)},
                RoundingMode.NearestEven)(using ${position(source)}) }
        staged.asExprOf[DeviceExpr[T]]
      else if strayLowPrecision(source) then report.errorAndAbort(lowPrecisionFlow, source.pos)
      else report.errorAndAbort("ScalaKernel does not support this primitive operation or conversion yet", source.pos)

    def traversal(term: Term, env: Environment, bindings: Expr[Params], builder: Expr[CudaDsl.BlockBuilder])(
        consume: Quotes ?=> TraversalPlan => Expr[Unit])(using Quotes): Expr[Unit] =
      val source = unwrapped(term)
      source match
        case reference: Ident => env.get(reference.symbol) match
          case Some(TraversalBinding(plan)) => consume(plan)
          case _ => report.errorAndAbort("ScalaKernel traversal plans cannot capture host values", source.pos)
        case _ if markerArguments(source, deviceRangeMethods).exists(args => args.size == 1 && args.head.size == 2) =>
          val List(from, until) = markerArguments(source, deviceRangeMethods).get.head
          val initial = expression[Int](from, env, bindings)
          val limit = expression[Int](until, env, bindings)
          // Plan construction captures bounds; terminal reuse does not recapture them.
          '{
            val start = CudaDsl.local($initial)(using I32, $builder, ${position(from)})
            val end = CudaDsl.local($limit)(using I32, $builder, ${position(until)})
            ${consume(TraversalPlan('{ Load(start, ${span(from.pos)}) },
              '{ Load(end, ${span(until.pos)}) }, Nil, TypeRepr.of[Int]))}
          }
        case _ => invocation(source) match
          case Some((selection, List(List(callback)))) if
              traversalMapMethods.contains(selection.symbol) || traversalGuardMethods.contains(selection.symbol) ||
                traversalFlatMapMethods.contains(selection.symbol) =>
            traversal(selection.qualifier, env, bindings, builder) { plan =>
              val (input, body) = unwrapped(callback) match
                case Lambda(List(input), body) if input.tpt.tpe.widen.dealias =:= plan.elementType => (input.symbol, body)
                case _ => report.errorAndAbort("ScalaKernel traversals require a literal matching primitive callback lambda", callback.pos)
              val guard = traversalGuardMethods.contains(selection.symbol)
              val flatten = traversalFlatMapMethods.contains(selection.symbol)
              // The method's inferred result already widens literal unions to the declared scalar type.
              val resultType = if guard then TypeRepr.of[Boolean] else source.tpe.widen.baseType(traversalSymbol) match
                case AppliedType(_, List(element)) => element.widen.dealias
                case _ => report.errorAndAbort("ScalaKernel requires a concrete traversal element type", source.pos)
              elementTypes(resultType, body)
              // Validate even an unused plan, without staging or executing its device mapping.
              val current = env.updated(input, placeholderElement(plan.elementType, callback))
              if flatten then
                val (factory, factoryEnv) = callbackBody(body, current, bindings)
                traversal(factory, factoryEnv, bindings, builder) { inner =>
                  if !(inner.elementType =:= resultType) then
                    report.errorAndAbort("ScalaKernel flatMap requires a matching traversal result", body.pos)
                  '{ () }
                }
              else elementValues(body, resultType, current, bindings)
              val operation = if guard then TraversalOperation.Guard
                else if flatten then TraversalOperation.Flattening else TraversalOperation.Mapping
              consume(plan.copy(stages = plan.stages :+ TraversalStage(input, body, env, resultType, operation),
                elementType = if guard then plan.elementType else resultType))
            }
          case _ => report.errorAndAbort("ScalaKernel traversal plans must originate from deviceRange; host collections and captures are not supported", source.pos)

    def traversalElement(stages: List[TraversalStage], element: ScopedBinding, bindings: Expr[Params],
        builder: Expr[CudaDsl.BlockBuilder])(consume: Quotes ?=> (ScopedBinding, Expr[CudaDsl.BlockBuilder]) => Expr[Unit])(
        using Quotes): Expr[Unit] = stages match
      case Nil => consume(element, builder)
      case stage :: tail =>
        val current = stage.environment.updated(stage.input, element)
        if stage.operation == TraversalOperation.Guard then
          val (predicate, predicateEnv) = callbackBody(stage.body, current, bindings)
          val condition = expression[Boolean](predicate, predicateEnv, bindings)
          val guarded: Expr[CudaDsl.BlockBuilder ?=> Unit] = '{ (nested: CudaDsl.BlockBuilder) ?=>
            ${traversalElement(tail, element, bindings, 'nested)(consume)} }
          '{ CudaDsl.when($condition)($guarded)(using $builder, ${position(stage.body)}) }
        else if stage.operation == TraversalOperation.Flattening then
          // Construct the inner plan after outer guards, once per accepted outer item.
          val (factory, factoryEnv) = callbackBody(stage.body, current, bindings)
          traversal(factory, factoryEnv, bindings, builder) { inner =>
            traverse(inner, bindings, builder, stage.body) { (item, active) =>
              traversalElement(tail, item, bindings, active)(consume)
            }
          }
        else snapshotElement(stage.body, stage.resultType, current, bindings, builder) { mapped =>
          traversalElement(tail, mapped, bindings, builder)(consume)
        }

    def traverse(plan: TraversalPlan, bindings: Expr[Params], builder: Expr[CudaDsl.BlockBuilder], source: Term)(
        consume: Quotes ?=> (ScopedBinding, Expr[CudaDsl.BlockBuilder]) => Expr[Unit])(using Quotes): Expr[Unit] =
      '{
        CudaDsl.gpuFor(${plan.from}, ${plan.until}) {
          (index: DeviceExpr[Int]) => (nested: CudaDsl.BlockBuilder) ?=>
            ${traversalElement(plan.stages, Binding('index.asTerm), bindings, 'nested)(consume)}
        }(using $builder, ${position(source)})
      }

    def reductionInstance[T: Type](source: Term, label: String)(using Quotes): Expr[CudaType[T]] =
      if !(source.tpe.widen.dealias =:= TypeRepr.of[T]) then
        report.errorAndAbort(s"ScalaKernel $label require a matching primitive value type", source.pos)
      val instance = Type.of[T] match
        case '[Int] => '{ I32 }
        case '[Float] => '{ F32 }
        case '[Double] => '{ F64 }
        case _ => report.errorAndAbort(s"ScalaKernel $label support Int, Float and Double values only", source.pos)
      instance.asExprOf[CudaType[T]]

    def combineLambda[T: Type](callback: Term, label: String)(using Quotes): (Symbol, Symbol, Term) =
      unwrapped(callback) match
        case Lambda(List(left, right), combineBody) if left.tpt.tpe.widen.dealias =:= TypeRepr.of[T] &&
            right.tpt.tpe.widen.dealias =:= TypeRepr.of[T] => (left.symbol, right.symbol, combineBody)
        case other => report.errorAndAbort(
          s"ScalaKernel $label require a literal matching two-parameter combine lambda", other.pos)

    def warpWidth(widthTerm: Option[Term], label: String)(using Quotes): Int = widthTerm match
      case None => 32
      case Some(term) => unwrapped(term) match
        case Literal(IntConstant(value)) if Set(1, 2, 4, 8, 16, 32).contains(value) => value
        case other => report.errorAndAbort(
          s"ScalaKernel $label widths must be compile-time constants 1, 2, 4, 8, 16 or 32", other.pos)

    def warpReductionGeometry(maskTerm: Term, widthTerm: Option[Term])(using Quotes): (Int, Int) =
      val (bits, maskPosition) = warpMaskBits(maskTerm)
      val width = warpWidth(widthTerm, "warp reduction")
      // Mirror the staged group rule so misuse fails at compile time instead of kernel construction.
      val lanes = java.lang.Integer.toUnsignedLong(bits)
      val complete = (0 until 32 by width).forall { start =>
        val group = ((1L << width) - 1L) << start
        val selected = lanes & group
        selected == 0L || selected == group
      }
      if !complete then report.errorAndAbort(
        "ScalaKernel warp reduction masks must contain complete aligned groups of the reduction width", maskPosition)
      (bits, width)

    def warpReduction[T: Type](source: Term, maskTerm: Term, valueTerm: Term, widthTerm: Option[Term],
        env: Environment, bindings: Expr[Params], builder: Expr[CudaDsl.BlockBuilder])(using Quotes): Expr[DeviceExpr[T]] =
      val instance = reductionInstance[T](source, "warp reductions")
      val (bits, width) = warpReductionGeometry(maskTerm, widthTerm)
      val value = expression[T](valueTerm, env, bindings)
      '{ CudaDsl.warp.reduceSum[T](UInt.fromBits(${Expr(bits)}), $value, ${Expr(width)})(using
        ${instance.asExprOf[WarpShuffleType[T]]}, ${instance.asExprOf[AdditiveType[T]]}, $builder, ${position(source)}) }

    def warpTreeReduction[T: Type](source: Term, maskTerm: Term, valueTerm: Term, widthTerm: Option[Term],
        callback: Term, env: Environment, bindings: Expr[Params], builder: Expr[CudaDsl.BlockBuilder])(using Quotes): Expr[DeviceExpr[T]] =
      val instance = reductionInstance[T](source, "warp reductions")
      val (bits, width) = warpReductionGeometry(maskTerm, widthTerm)
      val (leftInput, rightInput, combineBody) = combineLambda[T](callback, "warp tree reductions")
      val value = expression[T](valueTerm, env, bindings)
      '{ CudaDsl.warp.reduceTree[T](UInt.fromBits(${Expr(bits)}), $value, ${Expr(width)}) {
          (left: DeviceExpr[T], right: DeviceExpr[T]) =>
            ${
              val current = env.updated(leftInput, Binding('left.asTerm)).updated(rightInput, Binding('right.asTerm))
              val (translated, scope) = callbackBody(combineBody, current, bindings)
              expression[T](translated, scope, bindings)
            }
        }(using ${instance.asExprOf[WarpShuffleType[T]]}, $builder, ${position(source)}) }

    def warpShuffleCall[T: Type](source: Term, kind: WarpShuffleOperator[?], maskTerm: Term, valueTerm: Term,
        selectorTerm: Term, widthTerm: Option[Term], env: Environment, bindings: Expr[Params],
        builder: Expr[CudaDsl.BlockBuilder])(using Quotes): Expr[DeviceExpr[T]] =
      val instance = reductionInstance[T](source, "warp shuffles")
      val shuffleType = instance.asExprOf[WarpShuffleType[T]]
      val mask = warpMask(maskTerm)
      val width = warpWidth(widthTerm, "warp shuffle")
      val value = expression[T](valueTerm, env, bindings)
      def boundedSelector(): Int = unwrapped(selectorTerm) match
        case Literal(IntConstant(selector)) if selector >= 0 && selector <= 31 => selector
        case other => report.errorAndAbort(
          "ScalaKernel warp shuffle deltas and lane masks must be compile-time Int constants in 0 to 31", other.pos)
      kind match
        case WarpShuffleOperator.Direct =>
          unwrapped(selectorTerm) match
            case negative @ Literal(IntConstant(lane)) if lane < 0 =>
              report.errorAndAbort("ScalaKernel warp shuffle source lanes must be nonnegative", negative.pos)
            case _ => ()
          val sourceLane = expression[Int](selectorTerm, env, bindings)
          '{ CudaDsl.warp.shuffle[T]($mask, $value, $sourceLane, ${Expr(width)})(using $shuffleType, $builder, ${position(source)}) }
        case WarpShuffleOperator.Up =>
          val delta = '{ flight4s.core.ir.Literal(UInt.fromBits(${Expr(boundedSelector())}), U32, ${span(selectorTerm.pos)}) }
          '{ CudaDsl.warp.shuffleUp[T]($mask, $value, $delta, ${Expr(width)})(using $shuffleType, $builder, ${position(source)}) }
        case WarpShuffleOperator.Down =>
          val delta = '{ flight4s.core.ir.Literal(UInt.fromBits(${Expr(boundedSelector())}), U32, ${span(selectorTerm.pos)}) }
          '{ CudaDsl.warp.shuffleDown[T]($mask, $value, $delta, ${Expr(width)})(using $shuffleType, $builder, ${position(source)}) }
        case WarpShuffleOperator.Xor =>
          boundedSelector()
          val laneMask = expression[Int](selectorTerm, env, bindings)
          '{ CudaDsl.warp.shuffleXor[T]($mask, $value, $laneMask, ${Expr(width)})(using $shuffleType, $builder, ${position(source)}) }

    def atomicTarget(selection: Select)(using Quotes): Term =
      markerArguments(selection.qualifier, atomicMethods) match
        case Some(List(List(target))) => unwrapped(target)
        case _ => report.errorAndAbort(
          "ScalaKernel atomic operations require a direct pure atomic(target) receiver declared where they are used", selection.pos)

    def atomicElementInstance[t: Type](position: Position)(using Quotes): Expr[AtomicAddType[t]] =
      val instance = Type.of[t] match
        case '[Int] => '{ I32 }
        case '[Float] => '{ F32 }
        case _ => report.errorAndAbort("ScalaKernel atomics support Int and Float elements only", position)
      instance.asExprOf[AtomicAddType[t]]

    def atomicAddStatement(source: Term, selection: Select, valueTerm: Term, env: Environment,
        bindings: Expr[Params], builder: Expr[CudaDsl.BlockBuilder])(using Quotes): Expr[Unit] =
      val location = span(source.pos)
      invocation(atomicTarget(selection)) match
        case Some((access, List(List(index)))) if readMethods.contains(access.symbol) =>
          val array = binding(access.qualifier, env, bindings).getOrElse(
            report.errorAndAbort("ScalaKernel atomics require a read-write buffer element or rank-1 shared element target", access.pos))
          array.handle.tpe.widen.asType match
            case '[BufferParam[t, ReadWrite]] =>
              val instance = atomicElementInstance[t](source.pos)
              val handle = array.handle.asExprOf[BufferParam[t, ReadWrite]]
              val offset = expression[Int](index, env, bindings)
              val value = expression[t](valueTerm, env, bindings)
              '{ CudaDsl.atomicAdd[t, Global](BufferElement[t, ReadWrite]($handle.name, $offset, $handle.valueType, $location),
                  $value)(using $instance, $builder, ${position(source)}) }
            case _ => report.errorAndAbort("ScalaKernel atomics require a read-write buffer element target", access.pos)
        case Some((access, List(List(index)))) if sharedReadMethods.contains(access.symbol) ||
            dynamicReadMethods.contains(access.symbol) =>
          val array = binding(access.qualifier, env, bindings).getOrElse(
            report.errorAndAbort("ScalaKernel atomics require a read-write buffer element or rank-1 shared element target", access.pos))
          array.handle.tpe.widen.asType match
            case '[SharedArray[t, Rank1]] =>
              val instance = atomicElementInstance[t](source.pos)
              val handle = array.handle.asExprOf[SharedArray[t, Rank1]]
              val offset = expression[Int](index, env, bindings)
              val value = expression[t](valueTerm, env, bindings)
              '{ CudaDsl.atomicAdd[t, Shared](SharedElement($handle.name, Vector($offset), $handle.valueType, $location),
                  $value)(using $instance, $builder, ${position(source)}) }
            case _ => report.errorAndAbort("ScalaKernel atomics require a rank-1 shared element target", access.pos)
        case _ => report.errorAndAbort(
          "ScalaKernel atomics require a read-write buffer element or rank-1 shared element target", selection.pos)

    def atomicFetchInitializer[T: Type](source: Term, selection: Select, valueTerm: Term, env: Environment,
        bindings: Expr[Params], builder: Expr[CudaDsl.BlockBuilder])(using Quotes): Expr[DeviceExpr[T]] =
      if !(source.tpe.widen.dealias =:= TypeRepr.of[T]) then
        report.errorAndAbort("ScalaKernel atomics require a matching primitive value type", source.pos)
      val location = span(source.pos)
      val instance = atomicElementInstance[T](source.pos)
      invocation(atomicTarget(selection)) match
        case Some((access, List(List(index)))) if readMethods.contains(access.symbol) =>
          val array = binding(access.qualifier, env, bindings).getOrElse(
            report.errorAndAbort("ScalaKernel atomics require a read-write buffer element or rank-1 shared element target", access.pos))
          array.handle.tpe.widen.asType match
            case '[BufferParam[t, ReadWrite]] if TypeRepr.of[t] =:= TypeRepr.of[T] =>
              val handle = array.handle.asExprOf[BufferParam[T, ReadWrite]]
              val offset = expression[Int](index, env, bindings)
              val value = expression[T](valueTerm, env, bindings)
              '{ CudaDsl.atomicFetchAdd[T, Global](BufferElement[T, ReadWrite]($handle.name, $offset, $handle.valueType, $location),
                  $value)(using $instance, $builder, ${position(source)}) }
            case _ => report.errorAndAbort("ScalaKernel atomics require a read-write buffer element target", access.pos)
        case Some((access, List(List(index)))) if sharedReadMethods.contains(access.symbol) ||
            dynamicReadMethods.contains(access.symbol) =>
          val array = binding(access.qualifier, env, bindings).getOrElse(
            report.errorAndAbort("ScalaKernel atomics require a read-write buffer element or rank-1 shared element target", access.pos))
          array.handle.tpe.widen.asType match
            case '[SharedArray[t, Rank1]] if TypeRepr.of[t] =:= TypeRepr.of[T] =>
              val handle = array.handle.asExprOf[SharedArray[T, Rank1]]
              val offset = expression[Int](index, env, bindings)
              val value = expression[T](valueTerm, env, bindings)
              '{ CudaDsl.atomicFetchAdd[T, Shared](SharedElement($handle.name, Vector($offset), $handle.valueType, $location),
                  $value)(using $instance, $builder, ${position(source)}) }
            case _ => report.errorAndAbort("ScalaKernel atomics require a rank-1 shared element target", access.pos)
        case _ => report.errorAndAbort(
          "ScalaKernel atomics require a read-write buffer element or rank-1 shared element target", selection.pos)

    def memoryOrder(term: Term)(using Quotes): (MemoryOrder, Expr[MemoryOrder]) =
      val reference = unwrapped(term)
      val pure = reference match
        case _: Ident => reference.symbol.owner == memoryOrderModule.moduleClass
        case selection: Select => selection.qualifier.symbol == memoryOrderModule &&
          reference.symbol.owner == memoryOrderModule.moduleClass
        case _ => false
      if !pure then report.errorAndAbort(
        "ScalaKernel atomic orders must be direct MemoryOrder case references; dynamic or host-computed orders are not supported", reference.pos)
      reference.symbol.name match
        case "Relaxed" => (MemoryOrder.Relaxed, '{ MemoryOrder.Relaxed })
        case "Acquire" => (MemoryOrder.Acquire, '{ MemoryOrder.Acquire })
        case "Release" => (MemoryOrder.Release, '{ MemoryOrder.Release })
        case "AcquireRelease" => (MemoryOrder.AcquireRelease, '{ MemoryOrder.AcquireRelease })
        case "SequentiallyConsistent" => (MemoryOrder.SequentiallyConsistent, '{ MemoryOrder.SequentiallyConsistent })
        case _ => report.errorAndAbort(
          "ScalaKernel atomic orders must be direct MemoryOrder case references; dynamic or host-computed orders are not supported", reference.pos)

    def scopedAtomicInstance[t: Type](position: Position)(using Quotes): Expr[AtomicValueType[t]] =
      val instance = Type.of[t] match
        case '[Int] => '{ I32 }
        case '[Float] => '{ F32 }
        case '[Double] => '{ F64 }
        case _ => report.errorAndAbort("ScalaKernel scoped atomics support Int, Float and Double elements only", position)
      instance.asExprOf[AtomicValueType[t]]

    def scopedIntegralInstance[t: Type](position: Position)(using Quotes): Expr[AtomicIntegralType[t]] =
      Type.of[t] match
        case '[Int] => '{ I32 }.asExprOf[AtomicIntegralType[t]]
        case _ => report.errorAndAbort("ScalaKernel scoped integral atomics support Int elements only", position)

    def floatingMathInstance[t: Type](position: Position)(using Quotes): Expr[FloatingMathType[t]] =
      Type.of[t] match
        case '[Float] => '{ F32 }.asExprOf[FloatingMathType[t]]
        case '[Double] => '{ F64 }.asExprOf[FloatingMathType[t]]
        case _ => report.errorAndAbort("ScalaKernel device math supports Float and Double values only", position)

    def deviceMathArguments(term: Term): Option[(String, Term)] =
      deviceMathMethods.iterator.flatMap { (name, methods) =>
        markerArguments(term, methods).collect { case List(List(value)) => (name, value) }
      }.nextOption()

    def scopedAtomicTarget(selection: Select)(using Quotes): (Boolean, Term) =
      markerArguments(selection.qualifier, atomicDeviceMethods) match
        case Some(List(List(target))) => (true, unwrapped(target))
        case _ => markerArguments(selection.qualifier, atomicBlockMethods) match
          case Some(List(List(target))) => (false, unwrapped(target))
          case _ => report.errorAndAbort(
            "ScalaKernel atomic operations require a direct pure atomic(target) receiver declared where they are used", selection.pos)

    def scopedStoreStatement(source: Term, selection: Select, valueTerm: Term, orderTerm: Term,
        env: Environment, bindings: Expr[Params], builder: Expr[CudaDsl.BlockBuilder])(using Quotes): Expr[Unit] =
      val (device, target) = scopedAtomicTarget(selection)
      val (order, orderExpr) = memoryOrder(orderTerm)
      if !order.validForStore then report.errorAndAbort(
        "ScalaKernel atomic stores allow Relaxed, Release or SequentiallyConsistent orders only", orderTerm.pos)
      val location = span(source.pos)
      invocation(target) match
        case Some((access, List(List(index)))) if readMethods.contains(access.symbol) =>
          val array = binding(access.qualifier, env, bindings).getOrElse(
            report.errorAndAbort("ScalaKernel atomics require a read-write buffer element or rank-1 shared element target", access.pos))
          array.handle.tpe.widen.asType match
            case '[BufferParam[t, ReadWrite]] =>
              val instance = scopedAtomicInstance[t](source.pos)
              val handle = array.handle.asExprOf[BufferParam[t, ReadWrite]]
              val offset = expression[Int](index, env, bindings)
              val value = expression[t](valueTerm, env, bindings)
              if device then
                '{ CudaDsl.atomic.device[t](BufferElement[t, ReadWrite]($handle.name, $offset, $handle.valueType, $location))(using
                    $instance).store($value, $orderExpr)(using $builder, ${position(source)}) }
              else
                '{ CudaDsl.atomic.block[t, Global](BufferElement[t, ReadWrite]($handle.name, $offset, $handle.valueType, $location))(using
                    $instance).store($value, $orderExpr)(using $builder, ${position(source)}) }
            case _ => report.errorAndAbort("ScalaKernel atomics require a read-write buffer element target", access.pos)
        case Some((access, List(List(index)))) if sharedReadMethods.contains(access.symbol) ||
            dynamicReadMethods.contains(access.symbol) =>
          if device then report.errorAndAbort(
            "ScalaKernel device-scope atomics require a global read-write buffer element target", access.pos)
          val array = binding(access.qualifier, env, bindings).getOrElse(
            report.errorAndAbort("ScalaKernel atomics require a read-write buffer element or rank-1 shared element target", access.pos))
          array.handle.tpe.widen.asType match
            case '[SharedArray[t, Rank1]] =>
              val instance = scopedAtomicInstance[t](source.pos)
              val handle = array.handle.asExprOf[SharedArray[t, Rank1]]
              val offset = expression[Int](index, env, bindings)
              val value = expression[t](valueTerm, env, bindings)
              '{ CudaDsl.atomic.block[t, Shared](SharedElement($handle.name, Vector($offset), $handle.valueType, $location))(using
                  $instance).store($value, $orderExpr)(using $builder, ${position(source)}) }
            case _ => report.errorAndAbort("ScalaKernel atomics require a rank-1 shared element target", access.pos)
        case _ => report.errorAndAbort(
          "ScalaKernel atomics require a read-write buffer element or rank-1 shared element target", selection.pos)

    def scopedResultInitializer[T: Type](source: Term, selection: Select, operands: List[Term], orderTerm: Term,
        failureTerm: Option[Term], env: Environment, bindings: Expr[Params],
        builder: Expr[CudaDsl.BlockBuilder])(using Quotes): Expr[DeviceExpr[T]] =
      if !(source.tpe.widen.dealias =:= TypeRepr.of[T]) then
        report.errorAndAbort("ScalaKernel atomics require a matching primitive value type", source.pos)
      val (device, target) = scopedAtomicTarget(selection)
      val (order, orderExpr) = memoryOrder(orderTerm)
      if scopedLoadMethods.contains(selection.symbol) && !order.validForLoad then report.errorAndAbort(
        "ScalaKernel atomic loads allow Relaxed, Acquire or SequentiallyConsistent orders only", orderTerm.pos)
      // Mirrors core permitsFailure so illegal pairs fail at expansion, not validation.
      val failureExpr = failureTerm.map { term =>
        val (failureOrder, failure) = memoryOrder(term)
        if !order.permitsFailure(failureOrder) then report.errorAndAbort(
          "ScalaKernel compareExchange failure orders must be Relaxed, Acquire or SequentiallyConsistent and no stronger than the success order", term.pos)
        failure
      }
      val integral = scopedIntegralFetchMethods.contains(selection.symbol) ||
        scopedCompareExchangeMethods.contains(selection.symbol)
      val location = span(source.pos)
      val instance = scopedAtomicInstance[T](source.pos)
      val integralInstance = if integral then Some(scopedIntegralInstance[T](source.pos)) else None
      def staged[S <: Global | Shared: Type](ref: Expr[AtomicRef[T, S]]): Expr[DeviceExpr[T]] =
        if scopedLoadMethods.contains(selection.symbol) then
          '{ $ref.load($orderExpr)(using $builder, ${position(source)}) }
        else if scopedCompareExchangeMethods.contains(selection.symbol) then
          val expected = expression[T](operands(0), env, bindings)
          val desired = expression[T](operands(1), env, bindings)
          '{ $ref.compareExchange($expected, $desired, $orderExpr, ${failureExpr.get})(using
              ${integralInstance.get}, $builder, ${position(source)}) }
        else
          val value = expression[T](operands.head, env, bindings)
          if scopedExchangeMethods.contains(selection.symbol) then
            '{ $ref.exchange($value, $orderExpr)(using $builder, ${position(source)}) }
          else if scopedFetchAddMethods.contains(selection.symbol) then
            '{ $ref.fetchAdd($value, $orderExpr)(using $builder, ${position(source)}) }
          else if scopedFetchSubMethods.contains(selection.symbol) then
            '{ $ref.fetchSub($value, $orderExpr)(using $builder, ${position(source)}) }
          else if scopedFetchMinMethods.contains(selection.symbol) then
            '{ $ref.fetchMin($value, $orderExpr)(using ${integralInstance.get}, $builder, ${position(source)}) }
          else if scopedFetchMaxMethods.contains(selection.symbol) then
            '{ $ref.fetchMax($value, $orderExpr)(using ${integralInstance.get}, $builder, ${position(source)}) }
          else if scopedFetchAndMethods.contains(selection.symbol) then
            '{ $ref.fetchAnd($value, $orderExpr)(using ${integralInstance.get}, $builder, ${position(source)}) }
          else if scopedFetchOrMethods.contains(selection.symbol) then
            '{ $ref.fetchOr($value, $orderExpr)(using ${integralInstance.get}, $builder, ${position(source)}) }
          else
            '{ $ref.fetchXor($value, $orderExpr)(using ${integralInstance.get}, $builder, ${position(source)}) }
      invocation(target) match
        case Some((access, List(List(index)))) if readMethods.contains(access.symbol) =>
          val array = binding(access.qualifier, env, bindings).getOrElse(
            report.errorAndAbort("ScalaKernel atomics require a read-write buffer element or rank-1 shared element target", access.pos))
          array.handle.tpe.widen.asType match
            case '[BufferParam[t, ReadWrite]] if TypeRepr.of[t] =:= TypeRepr.of[T] =>
              val handle = array.handle.asExprOf[BufferParam[T, ReadWrite]]
              val offset = expression[Int](index, env, bindings)
              val place = '{ BufferElement[T, ReadWrite]($handle.name, $offset, $handle.valueType, $location) }
              if device then staged[Global]('{ CudaDsl.atomic.device[T]($place)(using $instance) })
              else staged[Global]('{ CudaDsl.atomic.block[T, Global]($place)(using $instance) })
            case _ => report.errorAndAbort("ScalaKernel atomics require a read-write buffer element target", access.pos)
        case Some((access, List(List(index)))) if sharedReadMethods.contains(access.symbol) ||
            dynamicReadMethods.contains(access.symbol) =>
          if device then report.errorAndAbort(
            "ScalaKernel device-scope atomics require a global read-write buffer element target", access.pos)
          val array = binding(access.qualifier, env, bindings).getOrElse(
            report.errorAndAbort("ScalaKernel atomics require a read-write buffer element or rank-1 shared element target", access.pos))
          array.handle.tpe.widen.asType match
            case '[SharedArray[t, Rank1]] if TypeRepr.of[t] =:= TypeRepr.of[T] =>
              val handle = array.handle.asExprOf[SharedArray[T, Rank1]]
              val offset = expression[Int](index, env, bindings)
              val place = '{ SharedElement($handle.name, Vector($offset), $handle.valueType, $location) }
              staged[Shared]('{ CudaDsl.atomic.block[T, Shared]($place)(using $instance) })
            case _ => report.errorAndAbort("ScalaKernel atomics require a rank-1 shared element target", access.pos)
        case _ => report.errorAndAbort(
          "ScalaKernel atomics require a read-write buffer element or rank-1 shared element target", selection.pos)

    def blockReductionCall[T: Type](source: Term, selection: Select, valueTerm: Term, callback: Option[Term],
        env: Environment, bindings: Expr[Params], builder: Expr[CudaDsl.BlockBuilder])(using Quotes): Expr[DeviceExpr[T]] =
      val scratch = binding(selection.qualifier, env, bindings).getOrElse(
        report.errorAndAbort("ScalaKernel block reductions must reference a declared blockReduction handle or immutable alias", selection.pos))
      val instance = reductionInstance[T](source, "block reductions")
      scratch.handle.tpe.widen.asType match
        case '[BlockReduction[t]] if TypeRepr.of[t] =:= TypeRepr.of[T] =>
          val handle = scratch.handle.asExprOf[BlockReduction[T]]
          val value = expression[T](valueTerm, env, bindings)
          callback match
            case None =>
              '{ $handle.sum($value)(using ${instance.asExprOf[AdditiveType[T]]}, $builder, ${position(source)}) }
            case Some(lambda) =>
              val (leftInput, rightInput, combineBody) = combineLambda[T](lambda, "block reductions")
              '{ $handle.reduceTree($value) { (left: DeviceExpr[T], right: DeviceExpr[T]) =>
                  ${
                    val current = env.updated(leftInput, Binding('left.asTerm)).updated(rightInput, Binding('right.asTerm))
                    val (translated, scope) = callbackBody(combineBody, current, bindings)
                    expression[T](translated, scope, bindings)
                  }
                }(using $builder, ${position(source)}) }
        case _ => report.errorAndAbort("ScalaKernel block reductions require a matching primitive value type", source.pos)

    def initializer[T: Type](term: Term, env: Environment, bindings: Expr[Params], builder: Expr[CudaDsl.BlockBuilder])(
        consume: Quotes ?=> Expr[DeviceExpr[T]] => Expr[Unit])(using Quotes): Expr[Unit] =
      val source = unwrapped(term)
      val reduction = markerArguments(source, warpReduceMethods).collect {
        case List(List(mask, value)) => (mask, value, None)
        case List(List(mask, value, width)) => (mask, value, Some(width))
      }
      val treeReduction = markerArguments(source, warpTreeMethods).collect {
        case List(List(mask, value), List(callback)) => (mask, value, None, callback)
        case List(List(mask, value, width), List(callback)) => (mask, value, Some(width), callback)
      }
      val blockCall = invocation(source).collect {
        case (selection, List(List(value))) if blockSumMethods.contains(selection.symbol) => (selection, value, None)
        case (selection, List(List(value), List(callback))) if blockTreeMethods.contains(selection.symbol) => (selection, value, Some(callback))
      }
      def shuffleArguments(methods: List[Symbol], kind: WarpShuffleOperator[?]) =
        markerArguments(source, methods).collect {
          case List(List(mask, value, selector)) => (kind, mask, value, selector, None)
          case List(List(mask, value, selector, width)) => (kind, mask, value, selector, Some(width))
        }
      val shuffleCall = shuffleArguments(warpShuffleMethods, WarpShuffleOperator.Direct)
        .orElse(shuffleArguments(warpShuffleUpMethods, WarpShuffleOperator.Up))
        .orElse(shuffleArguments(warpShuffleDownMethods, WarpShuffleOperator.Down))
        .orElse(shuffleArguments(warpShuffleXorMethods, WarpShuffleOperator.Xor))
      val atomicFetch = invocation(source).collect {
        case (selection, List(List(value))) if atomicFetchMethods.contains(selection.symbol) => (selection, value)
      }
      val scopedResult = invocation(source).collect {
        case (selection, List(List(order))) if scopedLoadMethods.contains(selection.symbol) =>
          (selection, Nil, order, None)
        case (selection, List(List(value, order))) if scopedResultMethods.contains(selection.symbol) &&
            !scopedLoadMethods.contains(selection.symbol) &&
            !scopedCompareExchangeMethods.contains(selection.symbol) => (selection, List(value), order, None)
        case (selection, List(List(expected, desired, success, failure)))
            if scopedCompareExchangeMethods.contains(selection.symbol) =>
          (selection, List(expected, desired), success, Some(failure))
      }
      invocation(source) match
        case Some((selection, List(List(initial), List(callback)))) if traversalFoldMethods.contains(selection.symbol) =>
          if !(source.tpe.widen.dealias =:= TypeRepr.of[T]) then
            report.errorAndAbort("ScalaKernel foldLeft requires a matching primitive accumulator type", source.pos)
          traversal(selection.qualifier, env, bindings, builder) { plan =>
            val (state, input, step) = unwrapped(callback) match
              case Lambda(List(state, input), step) if state.tpt.tpe.widen.dealias =:= TypeRepr.of[T] &&
                  input.tpt.tpe.widen.dealias =:= plan.elementType => (state.symbol, input.symbol, step)
              case _ => report.errorAndAbort("ScalaKernel foldLeft requires a literal matching two-parameter primitive step lambda", callback.pos)
            val seed = expression[T](initial, env, bindings)
            // Bounds are captured before the seed; each terminal gets its own ordered state.
            '{
              val accumulator = CudaDsl.local($seed)(using ${valueType[T]}, $builder, ${position(initial)})
              ${traverse(plan, bindings, builder, source) { (element, active) =>
                val current = env.updated(state, Binding('accumulator.asTerm)).updated(input, element)
                val (stepBody, stepEnv) = callbackBody(step, current, bindings)
                val updated = expression[T](stepBody, stepEnv, bindings)
                '{ CudaDsl.:=[T, Local](accumulator)($updated)(using $active, ${position(step)}) }
              }}
              ${consume('{ Load(accumulator, ${span(source.pos)}) })}
            }
          }
        case _ => reduction match
          case Some((mask, value, width)) =>
            consume(warpReduction[T](source, mask, value, width, env, bindings, builder))
          case None => treeReduction match
            case Some((mask, value, width, callback)) =>
              consume(warpTreeReduction[T](source, mask, value, width, callback, env, bindings, builder))
            case None => blockCall match
              case Some((selection, value, callback)) =>
                consume(blockReductionCall[T](source, selection, value, callback, env, bindings, builder))
              case None => shuffleCall match
                case Some((kind, mask, value, selector, width)) =>
                  consume(warpShuffleCall[T](source, kind, mask, value, selector, width, env, bindings, builder))
                case None => atomicFetch match
                  case Some((selection, value)) =>
                    consume(atomicFetchInitializer[T](source, selection, value, env, bindings, builder))
                  case None => scopedResult match
                    case Some((selection, operands, order, failure)) =>
                      consume(scopedResultInitializer[T](source, selection, operands, order, failure, env, bindings, builder))
                    case None => consume(expression[T](source, env, bindings))

    def tupleInitializer(term: Term, stateType: TypeRepr, env: Environment,
        bindings: Expr[Params], builder: Expr[CudaDsl.BlockBuilder])(
        consume: Quotes ?=> TupleBinding => Expr[Unit])(using Quotes): Expr[Unit] =
      val source = unwrapped(term)
      val fields = elementTypes(stateType, source)
      invocation(source) match
        case Some((selection, List(List(initial), List(callback)))) if traversalFoldMethods.contains(selection.symbol) =>
          if !(source.tpe.widen.dealias =:= stateType) then
            report.errorAndAbort("ScalaKernel foldLeft requires a matching tuple accumulator type", source.pos)
          traversal(selection.qualifier, env, bindings, builder) { plan =>
            val (state, input, step) = unwrapped(callback) match
              case Lambda(List(state, input), step) if state.tpt.tpe.widen.dealias =:= stateType &&
                  input.tpt.tpe.widen.dealias =:= plan.elementType => (state.symbol, input.symbol, step)
              case _ => report.errorAndAbort("ScalaKernel foldLeft requires a literal matching two-parameter step lambda", callback.pos)
            snapshotElement(initial, stateType, env, bindings, builder) {
              case accumulator: TupleBinding =>
                '{
                  ${traverse(plan, bindings, builder, source) { (element, active) =>
                    val current = env.updated(state, accumulator).updated(input, element)
                    snapshotElement(step, stateType, current, bindings, active) {
                      case updated: TupleBinding =>
                        // Every next field must read the previous state before any field is assigned.
                        fields.zip(accumulator.fields.zip(updated.fields)).foldRight('{ () }) {
                          case ((field, (target, value)), remaining) => field.asType match
                            case '[t] =>
                              val local = target.handle.asExprOf[LocalVariable[t]]
                              val next = readBinding[t](value, span(step.pos))
                              '{
                                CudaDsl.:=[t, Local]($local)($next)(using $active, ${position(step)})
                                $remaining
                              }
                        }
                      case _ => report.errorAndAbort("ScalaKernel foldLeft requires a tuple next state", step.pos)
                    }
                  }}
                  ${consume(accumulator)}
                }
              case _ => report.errorAndAbort("ScalaKernel foldLeft requires a tuple seed", initial.pos)
            }
          }
        case _ => report.errorAndAbort("ScalaKernel tuple locals must directly initialize an immutable foldLeft result", source.pos)

    def statement(term: Term, env: Environment, bindings: Expr[Params], builder: Expr[CudaDsl.BlockBuilder],
        sharedRoot: Option[Expr[CudaDsl.BlockBuilder]] = None)(using Quotes): Expr[Unit] =
      val source = unwrapped(term)
      val location = span(source.pos)
      val blockAfter = markerArguments(source, blockAfterMethods, syncReceiver).collect { case List(List(body)) => body }
      val warpSync = markerArguments(source, warpSyncMethods, syncReceiver).collect { case List(List(mask)) => mask }
      val warpAfter = markerArguments(source, warpAfterMethods, syncReceiver).collect { case List(List(mask), List(body)) => (mask, body) }
      source match
        case Literal(UnitConstant()) => '{ () }
        case branch: If =>
          val condition = expression[Boolean](branch.cond, env, bindings)
          val yes: Expr[CudaDsl.BlockBuilder ?=> Unit] = '{ (nested: CudaDsl.BlockBuilder) ?=>
            ${statements(branch.thenp, env, bindings, 'nested)} }
          val noAlternative = unwrapped(branch.elsep) match
            case Literal(UnitConstant()) => true
            case _ => false
          if noAlternative then
            '{ CudaDsl.when($condition)($yes)(using $builder, ${position(source)}) }
          else
            val no: Expr[CudaDsl.BlockBuilder ?=> Unit] = '{ (nested: CudaDsl.BlockBuilder) ?=>
              ${statements(branch.elsep, env, bindings, 'nested)} }
            '{ CudaDsl.gpuIf($condition)($yes)($no)(using $builder, ${position(source)}) }
        case block: Block =>
          // Unconditional scopes retain allocation ownership; branches and loops do not.
          val nestedBody: Expr[CudaDsl.BlockBuilder ?=> Unit] = '{ (nested: CudaDsl.BlockBuilder) ?=>
            ${statements(block, env, bindings, 'nested, sharedRoot)} }
          '{ CudaDsl.scoped($nestedBody)(using $builder, ${position(source)}) }
        case assignment: Assign => assignment.lhs match
          case reference: Ref =>
            binding(reference, env, bindings).filter(_.mutable) match
              case Some(bound) =>
                bound.handle.tpe.widen.asType match
                  case '[LocalVariable[t]] =>
                    val handle = bound.handle.asExprOf[LocalVariable[t]]
                    val value = expression[t](assignment.rhs, env, bindings)
                    '{ CudaDsl.:=[t, Local]($handle)($value)(using $builder, ${position(source)}) }
                  case _ => report.errorAndAbort("ScalaKernel assignments must target a device local; host mutation is not supported", source.pos)
              case None => report.errorAndAbort("ScalaKernel assignments must target a device local; host mutation is not supported", source.pos)
          case _ => report.errorAndAbort("ScalaKernel assignments must target a device local; host mutation is not supported", source.pos)
        case _ if markerArguments(source, barrierMethods).contains(List(Nil)) ||
            markerArguments(source, blockSyncMethods, syncReceiver).contains(List(Nil)) =>
          '{ CudaDsl.barrier()(using $builder, ${position(source)}) }
        case _ if blockAfter.isDefined =>
          val nestedBody: Expr[CudaDsl.BlockBuilder ?=> Unit] = '{ (nested: CudaDsl.BlockBuilder) ?=>
            ${statements(blockAfter.get, env, bindings, 'nested, sharedRoot)} }
          '{
            CudaDsl.scoped($nestedBody)(using $builder, ${position(source)})
            CudaDsl.barrier()(using $builder, ${position(source)})
          }
        case _ if warpSync.isDefined =>
          '{ CudaDsl.warp.sync(${warpMask(warpSync.get)})(using $builder, ${position(source)}) }
        case _ if warpAfter.isDefined =>
          val (mask, body) = warpAfter.get
          val nestedBody: Expr[CudaDsl.BlockBuilder ?=> Unit] = '{ (nested: CudaDsl.BlockBuilder) ?=>
            ${statements(body, env, bindings, 'nested, sharedRoot)} }
          '{
            CudaDsl.scoped($nestedBody)(using $builder, ${position(source)})
            CudaDsl.warp.sync(${warpMask(mask)})(using $builder, ${position(source)})
          }
        case _ => invocation(source) match
          case Some((selection, List(List(callback)))) if traversalForeachMethods.contains(selection.symbol) =>
            traversal(selection.qualifier, env, bindings, builder) { plan =>
              val (input, loopBody) = unwrapped(callback) match
                case Lambda(List(input), loopBody) if input.tpt.tpe.widen.dealias =:= plan.elementType => (input.symbol, loopBody)
                case _ => report.errorAndAbort("ScalaKernel traversals require a literal matching primitive callback lambda", callback.pos)
              traverse(plan, bindings, builder, source) { (element, active) =>
                statements(loopBody, env.updated(input, element), bindings, active)
              }
            }
          case Some((selection, List(List(callback)))) if
              rangeForeachMethods.contains(selection.symbol) || filteredForeachMethods.contains(selection.symbol) =>
            def range(term: Term): (Term, Term, List[(Symbol, Term)]) = invocation(term) match
              case Some((filter, List(List(predicate)))) if withFilterMethods.contains(filter.symbol) =>
                val (from, until, guards) = range(filter.qualifier)
                val guard = unwrapped(predicate) match
                  case Lambda(List(index), condition) if index.tpt.tpe =:= TypeRepr.of[Int] => (index.symbol, condition)
                  case _ => report.errorAndAbort("ScalaKernel range guards require a literal Int predicate lambda", predicate.pos)
                (from, until, guards :+ guard)
              case Some((bounds, List(List(end)))) if untilMethods.contains(bounds.symbol) =>
                unwrapped(bounds.qualifier) match
                  case Apply(wrapper, List(start)) if intWrapperMethods.contains(wrapper.symbol) && (wrapper match
                      case _: Ident => true
                      case Select(qualifier, _) => isPureModuleChain(qualifier)
                      case _ => false) =>
                    (start, end, Nil)
                  case _ => report.errorAndAbort("ScalaKernel range loops require Scala Int start until end", bounds.pos)
              case _ => report.errorAndAbort(
                "ScalaKernel range loops require direct start until end with unit stride; other range forms are not supported yet", term.pos)
            val (from, until, guards) = range(selection.qualifier)
            val (index, loopBody) = unwrapped(callback) match
              case Lambda(List(index), loopBody) if index.tpt.tpe =:= TypeRepr.of[Int] => (index.symbol, loopBody)
              case _ => report.errorAndAbort("ScalaKernel range loops require a literal Int loop-body lambda", callback.pos)
            val initial = expression[Int](from, env, bindings)
            val limit = expression[Int](until, env, bindings)
            def guarded(remaining: List[(Symbol, Term)], loopIndex: Expr[DeviceExpr[Int]],
                activeBuilder: Expr[CudaDsl.BlockBuilder])(using Quotes): Expr[Unit] = remaining match
              case Nil => statements(loopBody, env.updated(index, Binding(loopIndex.asTerm)), bindings, activeBuilder)
              case (guardIndex, predicate) :: tail =>
                val condition = expression[Boolean](predicate, env.updated(guardIndex, Binding(loopIndex.asTerm)), bindings)
                val body: Expr[CudaDsl.BlockBuilder ?=> Unit] = '{ (nested: CudaDsl.BlockBuilder) ?=>
                  ${guarded(tail, loopIndex, 'nested)} }
                // Chained withFilter predicates run in order, and later predicates must stay lazy.
                '{ CudaDsl.when($condition)($body)(using $activeBuilder, ${position(predicate)}) }
            // Scala constructs its Range before foreach; body stores must not change its bounds.
            '{
              val start = CudaDsl.local($initial)(using I32, $builder, ${position(from)})
              val end = CudaDsl.local($limit)(using I32, $builder, ${position(until)})
              CudaDsl.gpuFor(Load(start, ${span(from.pos)}), Load(end, ${span(until.pos)})) {
                (loopIndex: DeviceExpr[Int]) => (nested: CudaDsl.BlockBuilder) ?=>
                  ${guarded(guards, 'loopIndex, 'nested)}
              }(using $builder, ${position(source)})
            }
          case Some((selection, List(List(value)))) if atomicAddMethods.contains(selection.symbol) =>
            atomicAddStatement(source, selection, value, env, bindings, builder)
          case Some((selection, List(List(value, order)))) if scopedStoreMethods.contains(selection.symbol) =>
            scopedStoreStatement(source, selection, value, order, env, bindings, builder)
          case Some((selection, List(List(index, value), _))) if writeMethods.contains(selection.symbol) =>
            val array = binding(selection.qualifier, env, bindings).getOrElse(
              report.errorAndAbort("device array writes must reference a kernel parameter", selection.pos))
            array.handle.tpe.widen.asType match
              case '[BufferParam[t, ReadWrite]] =>
                val handle = array.handle.asExprOf[BufferParam[t, ReadWrite]]
                val offset = expression[Int](index, env, bindings)
                val initial = storedValue[t](value, env, bindings)
                '{ CudaDsl.:=[t, Global](BufferElement[t, ReadWrite]($handle.name, $offset,
                    $handle.valueType, $location))($initial)(using $builder, ${position(source)}) }
              case _ => report.errorAndAbort("ScalaKernel writes require an output buffer", source.pos)
          case Some((selection, List(List(index, value)))) if sharedWriteMethods.contains(selection.symbol) ||
              dynamicWriteMethods.contains(selection.symbol) =>
            val array = binding(selection.qualifier, env, bindings).getOrElse(
              report.errorAndAbort("shared array writes must reference a declared shared array or immutable alias", selection.pos))
            array.handle.tpe.widen.asType match
              case '[SharedArray[t, Rank1]] =>
                val handle = array.handle.asExprOf[SharedArray[t, Rank1]]
                val offset = expression[Int](index, env, bindings)
                val initial = storedValue[t](value, env, bindings)
                '{ CudaDsl.:=[t, Shared](SharedElement($handle.name, Vector($offset),
                    $handle.valueType, $location))($initial)(using $builder, ${position(source)}) }
              case _ => report.errorAndAbort("shared array writes require shared storage", selection.pos)
          case Some((selection, List(List(index, value)))) if localWriteMethods.contains(selection.symbol) =>
            val array = binding(selection.qualifier, env, bindings).getOrElse(
              report.errorAndAbort("ScalaKernel local array accesses must reference a declared local array or immutable alias", selection.pos))
            array.handle.tpe.widen.asType match
              case '[LocalArray[t]] =>
                val handle = array.handle.asExprOf[LocalArray[t]]
                val offset = expression[Int](index, env, bindings)
                val initial = storedValue[t](value, env, bindings)
                '{ CudaDsl.:=[t, Local](LocalArrayElement($handle.name, $offset,
                    $handle.valueType, $location))($initial)(using $builder, ${position(source)}) }
              case _ => report.errorAndAbort("ScalaKernel local array accesses require local storage", selection.pos)
          case Some((selection, List(List(row, column, value)))) if shared2WriteMethods.contains(selection.symbol) =>
            val array = binding(selection.qualifier, env, bindings).getOrElse(
              report.errorAndAbort("shared array writes must reference a declared shared array or immutable alias", selection.pos))
            array.handle.tpe.widen.asType match
              case '[SharedArray[t, Rank2]] =>
                val handle = array.handle.asExprOf[SharedArray[t, Rank2]]
                val rowOffset = expression[Int](row, env, bindings)
                val columnOffset = expression[Int](column, env, bindings)
                val initial = storedValue[t](value, env, bindings)
                '{ CudaDsl.:=[t, Shared](SharedElement($handle.name, Vector($rowOffset, $columnOffset),
                    $handle.valueType, $location))($initial)(using $builder, ${position(source)}) }
              case _ => report.errorAndAbort("shared array writes require shared storage", selection.pos)
          case Some((selection, List(List(layer, row, column, value)))) if shared3WriteMethods.contains(selection.symbol) =>
            val array = binding(selection.qualifier, env, bindings).getOrElse(
              report.errorAndAbort("shared array writes must reference a declared shared array or immutable alias", selection.pos))
            array.handle.tpe.widen.asType match
              case '[SharedArray[t, Rank3]] =>
                val handle = array.handle.asExprOf[SharedArray[t, Rank3]]
                val layerOffset = expression[Int](layer, env, bindings)
                val rowOffset = expression[Int](row, env, bindings)
                val columnOffset = expression[Int](column, env, bindings)
                val initial = storedValue[t](value, env, bindings)
                '{ CudaDsl.:=[t, Shared](SharedElement($handle.name, Vector($layerOffset, $rowOffset, $columnOffset),
                    $handle.valueType, $location))($initial)(using $builder, ${position(source)}) }
              case _ => report.errorAndAbort("shared array writes require shared storage", selection.pos)
          case _ => report.errorAndAbort("ScalaKernel supports assignments, if statements and direct until range loops with guards only; other loops and host effects are not supported yet", source.pos)

    def statements(term: Term, env: Environment, bindings: Expr[Params], builder: Expr[CudaDsl.BlockBuilder],
        sharedRoot: Option[Expr[CudaDsl.BlockBuilder]] = None)(using Quotes): Expr[Unit] =
      def next(pending: List[Statement], result: Term, current: Environment)(using Quotes): Expr[Unit] = pending match
        case Nil => statement(result, current, bindings, builder, sharedRoot)
        case (value: ValDef) :: tail =>
          if value.symbol.flags.is(Flags.Lazy) || value.rhs.isEmpty then
            report.errorAndAbort("ScalaKernel locals must be initialized and cannot be lazy", value.pos)
          val rhs = value.rhs.get
          val mutable = value.symbol.flags.is(Flags.Mutable)
          val tupleAlias = unwrapped(rhs) match
            case reference: Ident => current.get(reference.symbol).collect { case tuple: TupleBinding => tuple }
            case _ => None
          val isBuffer = value.tpt.tpe.widen.baseType(arraySymbol) match
            case AppliedType(_, _) => true
            case _ => false
          val isTraversal = value.tpt.tpe.widen.baseType(traversalSymbol) match
            case AppliedType(_, _) => true
            case _ => false
          val declaredType = value.tpt.tpe.widen.dealias
          def ranked(marker: Symbol): Boolean = declaredType.baseType(marker) match
            case AppliedType(_, _) => true
            case _ => false
          val sharedMarker =
            if ranked(sharedSymbol) then Some((sharedArrayMethods, "sharedArray", 1))
            else if ranked(shared2Symbol) then Some((sharedArray2DMethods, "sharedArray2D", 2))
            else if ranked(shared3Symbol) then Some((sharedArray3DMethods, "sharedArray3D", 3))
            else None
          val isTupleFold = tupleValueType(declaredType) <:< TypeRepr.of[Tuple] && invocation(rhs).exists {
            (selection, _) => traversalFoldMethods.contains(selection.symbol)
          }
          if ranked(dynamicSymbol) then
            if mutable then report.errorAndAbort("ScalaKernel shared array bindings must be immutable", value.pos)
            binding(rhs, current, bindings) match
              case Some(original) => next(tail, result, current.updated(value.symbol, original))
              case None => markerArguments(rhs, dynamicSharedArrayMethods) match
                case Some(List(Nil)) =>
                  val root = sharedRoot.getOrElse(report.errorAndAbort(
                    "ScalaKernel shared arrays must be declared outside branches and loops", value.pos))
                  declaredType.asType match
                    case '[ScalaKernel.DeviceDynamicSharedArray[t]] if storageElement(TypeRepr.of[t]) =>
                      '{
                        val handle = CudaDsl.dynamicSharedArray[t]()(using ${storageType[t]}, $root, ${position(value)})
                        ${next(tail, result, current.updated(value.symbol, Binding('handle.asTerm)))}
                      }
                    case _ => report.errorAndAbort("ScalaKernel shared arrays support Int, Float, Double, Boolean, Float16 and BFloat16 elements only", value.pos)
                case _ => report.errorAndAbort("ScalaKernel shared arrays require a direct dynamicSharedArray declaration or immutable alias", rhs.pos)
          else if sharedMarker.isDefined then
            val (declarationMethods, markerName, rank) = sharedMarker.get
            if mutable then report.errorAndAbort("ScalaKernel shared array bindings must be immutable", value.pos)
            binding(rhs, current, bindings) match
              case Some(original) => next(tail, result, current.updated(value.symbol, original))
              case None => markerArguments(rhs, declarationMethods) match
                case Some(List(dimensions)) if dimensions.size == rank =>
                  val root = sharedRoot.getOrElse(report.errorAndAbort(
                    "ScalaKernel shared arrays must be declared outside branches and loops", value.pos))
                  val counts = dimensions.map { dimension => unwrapped(dimension) match
                    case Literal(IntConstant(count)) if count > 0 => count
                    case _ => report.errorAndAbort("ScalaKernel shared array sizes must be positive compile-time Int constants", dimension.pos)
                  }
                  declaredType.asType match
                    case '[ScalaKernel.DeviceSharedArray[t]] if rank == 1 && storageElement(TypeRepr.of[t]) =>
                      '{
                        val handle = CudaDsl.sharedArray[t](${Expr(counts(0))})(using ${storageType[t]}, $root, ${position(value)})
                        ${next(tail, result, current.updated(value.symbol, Binding('handle.asTerm)))}
                      }
                    case '[ScalaKernel.DeviceSharedArray2D[t]] if rank == 2 && storageElement(TypeRepr.of[t]) =>
                      '{
                        val handle = CudaDsl.sharedArray2D[t](${Expr(counts(0))}, ${Expr(counts(1))})(using ${storageType[t]}, $root, ${position(value)})
                        ${next(tail, result, current.updated(value.symbol, Binding('handle.asTerm)))}
                      }
                    case '[ScalaKernel.DeviceSharedArray3D[t]] if rank == 3 && storageElement(TypeRepr.of[t]) =>
                      '{
                        val handle = CudaDsl.sharedArray3D[t](${Expr(counts(0))}, ${Expr(counts(1))}, ${Expr(counts(2))})(using ${storageType[t]}, $root, ${position(value)})
                        ${next(tail, result, current.updated(value.symbol, Binding('handle.asTerm)))}
                      }
                    case _ => report.errorAndAbort("ScalaKernel shared arrays support Int, Float, Double, Boolean, Float16 and BFloat16 elements only", value.pos)
                case _ => report.errorAndAbort(s"ScalaKernel shared arrays require a direct $markerName declaration or immutable alias", rhs.pos)
          else if ranked(localStorageSymbol) then
            if mutable then report.errorAndAbort("ScalaKernel local array bindings must be immutable", value.pos)
            binding(rhs, current, bindings) match
              case Some(original) => next(tail, result, current.updated(value.symbol, original))
              case None => markerArguments(rhs, localArrayDeclarationMethods) match
                case Some(List(List(size))) =>
                  // Same placement rule as shared storage; the array itself is thread-private.
                  val root = sharedRoot.getOrElse(report.errorAndAbort(
                    "ScalaKernel local arrays must be declared outside branches and loops", value.pos))
                  val count = unwrapped(size) match
                    case Literal(IntConstant(count)) if count > 0 => count
                    case _ => report.errorAndAbort("ScalaKernel local array sizes must be positive compile-time Int constants", size.pos)
                  declaredType.asType match
                    case '[ScalaKernel.DeviceLocalArray[t]] if storageElement(TypeRepr.of[t]) =>
                      '{
                        val handle = CudaDsl.localArray[t](${Expr(count)})(using ${storageType[t]}, $root, ${position(value)})
                        ${next(tail, result, current.updated(value.symbol, Binding('handle.asTerm)))}
                      }
                    case _ => report.errorAndAbort("ScalaKernel local arrays support Int, Float, Double, Boolean, Float16 and BFloat16 elements only", value.pos)
                case _ => report.errorAndAbort("ScalaKernel local arrays require a direct localArray declaration or immutable alias", rhs.pos)
          else if ranked(deviceAtomicSymbol) || ranked(scopedAtomicSymbol) then
            report.errorAndAbort("ScalaKernel atomic views must be consumed immediately by one atomic operation", value.pos)
          else if ranked(blockReductionSymbol) then
            if mutable then report.errorAndAbort("ScalaKernel block reduction bindings must be immutable", value.pos)
            binding(rhs, current, bindings) match
              case Some(original) => next(tail, result, current.updated(value.symbol, original))
              case None => markerArguments(rhs, blockReductionMethods) match
                case Some(List(List(size))) =>
                  val root = sharedRoot.getOrElse(report.errorAndAbort(
                    "ScalaKernel block reductions must be declared outside branches and loops", value.pos))
                  val threads = unwrapped(size) match
                    case Literal(IntConstant(count)) if count >= 1 && count <= 1024 && (count & (count - 1)) == 0 => count
                    case other => report.errorAndAbort(
                      "ScalaKernel block reduction thread counts must be compile-time power-of-two Int constants from 1 through 1024", other.pos)
                  declaredType.asType match
                    case '[ScalaKernel.DeviceBlockReduction[t]] if exactPrimitive(TypeRepr.of[t]) && !(TypeRepr.of[t] =:= TypeRepr.of[Boolean]) =>
                      '{
                        val handle = CudaDsl.block.reduction[t](flight4s.core.launch.Block.x(${Expr(threads)}))(using ${valueType[t]}, $root, ${position(value)})
                        ${next(tail, result, current.updated(value.symbol, Binding('handle.asTerm)))}
                      }
                    case _ => report.errorAndAbort("ScalaKernel block reductions support Int, Float and Double elements only", value.pos)
                case _ => report.errorAndAbort("ScalaKernel block reductions require a direct blockReduction declaration or immutable alias", rhs.pos)
          else if tupleAlias.isDefined && !mutable && (declaredType =:= rhs.tpe.widen.dealias) then
            next(tail, result, current.updated(value.symbol, tupleAlias.get))
          else if isTupleFold then
            if mutable then report.errorAndAbort("ScalaKernel tuple fold results must be immutable", value.pos)
            tupleInitializer(rhs, declaredType, current, bindings, builder) { initial =>
              next(tail, result, current.updated(value.symbol, initial))
            }
          else if isTraversal then
            if mutable then report.errorAndAbort("ScalaKernel traversal plans must be immutable", value.pos)
            traversal(rhs, current, bindings, builder) { plan =>
              next(tail, result, current.updated(value.symbol, TraversalBinding(plan)))
            }
          else if isBuffer && !mutable then
            val original = binding(rhs, current, bindings).getOrElse(
              report.errorAndAbort(s"buffer aliases must reference kernel parameters: ${rhs.show}", rhs.pos))
            next(tail, result, current.updated(value.symbol, original))
          else
            if !primitive(declaredType) then
              if carriesLowPrecision(declaredType) || strayLowPrecision(rhs) then report.errorAndAbort(lowPrecisionFlow, value.pos)
              report.errorAndAbort("ScalaKernel supports primitive locals and immutable buffer aliases only", value.pos)
            declaredType.asType match
              case '[t] =>
                initializer[t](rhs, current, bindings, builder) { initial =>
                  '{
                    val handle = CudaDsl.local($initial)(using ${valueType[t]}, $builder, ${position(value)})
                    ${next(tail, result, current.updated(value.symbol, Binding('handle.asTerm, mutable)))}
                  }
                }
        case (term: Term) :: tail =>
          '{ ${statement(term, current, bindings, builder, sharedRoot)}; ${next(tail, result, current)} }
        case unsupported :: _ => report.errorAndAbort("ScalaKernel does not support local definitions or imports inside the body", unsupported.pos)
      unwrapped(term) match
        case Block(pending, result) => next(pending, result, env)
        case other => statement(other, env, bindings, builder, sharedRoot)

    '{
      val kernelName = $name
      val kernelSignature = $signature
      CudaDsl.kernel(kernelName, kernelSignature) { bindings =>
        (builder: CudaDsl.BlockBuilder) ?=> ${statements(sourceBody, Map.empty, 'bindings, 'builder, Some('builder))}
      }
    }
