package flight4s.core.frontend

import scala.annotation.experimental
import munit.FunSuite
import flight4s.frontend.examples.ScalaKernels
import flight4s.core.codegen.{CudaCodegen, DynamicSharedMemoryRequirement}
import flight4s.core.dsl.{CudaDsl, DslSourcePosition}
import flight4s.core.dsl.CudaDsl.*
import flight4s.core.ir.*
import flight4s.core.types.{BF16, BFloat16, CudaType, F16, Float16, UInt}
import flight4s.core.launch.{Block as LaunchBlock}

@experimental
class ScalaKernelIrSuite extends FunSuite:
  private def all(block: Block): Vector[Stmt] = block.statements.flatMap {
    case branch: IfThen => Vector(branch) ++ all(branch.thenBlock) ++ branch.elseBlock.toVector.flatMap(all)
    case scope: ScopedBlock => Vector(scope) ++ all(scope.body)
    case loop: ForLoop => Vector(loop) ++ all(loop.body)
    case statement => Vector(statement)
  }

  // Reference code has different locations. Only spans are aligned, never operations or values.
  private def alignPlace[T, S <: AddressSpace, M <: AccessMode](expected: Place[T, S, M],
      actual: Place[?, ?, ?]): Place[T, S, M] =
    val result: Place[?, ?, ?] = (expected, actual) match
      case (left: LocalVariable[?], right: LocalVariable[?]) => left.copy(span = right.span)
      case (left: BufferElement[?, ?], right: BufferElement[?, ?]) =>
        left.copy(index = align(left.index, right.index), span = right.span)
      case (left: SharedElement[?], right: SharedElement[?]) =>
        assertEquals(left.indices.size, right.indices.size)
        left.copy(indices = left.indices.zip(right.indices).map(align), span = right.span)
      case (left: LocalArrayElement[?], right: LocalArrayElement[?]) =>
        left.copy(index = align(left.index, right.index), span = right.span)
      case _ => fail(s"place shapes differ: $expected / $actual")
    result.asInstanceOf[Place[T, S, M]]

  private def align[T](expected: Expr[T], actual: Expr[?]): Expr[T] =
    val result: Expr[?] = (expected, actual) match
      case (left: Literal[?], right: Literal[?]) => left.copy(span = right.span)
      case (left: Intrinsic[?], right: Intrinsic[?]) => left.copy(span = right.span)
      case (left: ScalarParam[?], _: ScalarParam[?]) => left
      case (left: LoopIndex, right: LoopIndex) => left.copy(span = right.span)
      case (left: Load[?, ?, ?], right: Load[?, ?, ?]) =>
        left.copy(from = alignPlace(left.from, right.from), span = right.span)
      case (left: Binary[?], right: Binary[?]) =>
        left.copy(left = align(left.left, right.left), right = align(left.right, right.right), span = right.span)
      case (left: Compare[?], right: Compare[?]) =>
        left.copy(left = align(left.left, right.left), right = align(left.right, right.right), span = right.span)
      case (left: Conditional[?], right: Conditional[?]) =>
        left.copy(condition = align(left.condition, right.condition), whenTrue = align(left.whenTrue, right.whenTrue),
          whenFalse = align(left.whenFalse, right.whenFalse), span = right.span)
      case (left: UnaryMath[?], right: UnaryMath[?]) =>
        assert(left.operator == right.operator, s"math operators differ: $left / $right")
        left.copy(value = align(left.value, right.value), span = right.span)
      case (left: SignedShift, right: SignedShift) =>
        assert(left.operator == right.operator, s"shift operators differ: $left / $right")
        left.copy(value = align(left.value, right.value), distance = align(left.distance, right.distance), span = right.span)
      case (left: Convert[?, ?], right: Convert[?, ?]) =>
        assert(left.valueType == right.valueType && left.rounding == right.rounding &&
          left.saturation == right.saturation, s"conversion policies differ: $left / $right")
        left.copy(value = align(left.value, right.value), span = right.span)
      case _ => fail(s"expression shapes differ: $expected / $actual")
    result.asInstanceOf[Expr[T]]

  private def alignBlock(expected: Block, actual: Block): Block =
    assertEquals(expected.statements.size, actual.statements.size)
    Block(expected.statements.zip(actual.statements).map { (left, right) => (left, right) match
      case (left: LocalDeclaration[?], right: LocalDeclaration[?]) =>
        left.copy(local = left.local.copy(span = right.local.span), initial = align(left.initial, right.initial), span = right.span)
      case (left: LocalArrayDeclaration[?], right: LocalArrayDeclaration[?]) =>
        left.copy(array = left.array.copy(span = right.array.span), span = right.span)
      case (left: Store[?, ?], right: Store[?, ?]) =>
        left.copy(to = alignPlace(left.to, right.to), value = align(left.value, right.value), span = right.span)
      case (left: IfThen, right: IfThen) =>
        assertEquals(left.elseBlock.isDefined, right.elseBlock.isDefined)
        left.copy(condition = align(left.condition, right.condition), thenBlock = alignBlock(left.thenBlock, right.thenBlock),
          elseBlock = left.elseBlock.zip(right.elseBlock).map(alignBlock), span = right.span)
      case (left: ForLoop, right: ForLoop) =>
        left.copy(index = left.index.copy(span = right.index.span), from = align(left.from, right.from),
          until = align(left.until, right.until), body = alignBlock(left.body, right.body), span = right.span)
      case (left: ScopedBlock, right: ScopedBlock) =>
        left.copy(body = alignBlock(left.body, right.body), span = right.span)
      case (left: Barrier, right: Barrier) => left.copy(span = right.span)
      case (left: WarpBarrier, right: WarpBarrier) =>
        left.copy(mask = align(left.mask, right.mask), span = right.span)
      case (left: AtomicAdd[?, ?], right: AtomicAdd[?, ?]) =>
        left.copy(target = alignPlace(left.target, right.target), value = align(left.value, right.value), span = right.span)
      case (left: AtomicFetchAdd[?, ?], right: AtomicFetchAdd[?, ?]) =>
        left.copy(local = left.local.copy(span = right.local.span), target = alignPlace(left.target, right.target),
          value = align(left.value, right.value), span = right.span)
      case (left: AtomicStore[?, ?], right: AtomicStore[?, ?]) =>
        assert(left.order == right.order && left.scope == right.scope, s"atomic semantics differ: $left / $right")
        left.copy(target = alignPlace(left.target, right.target), value = align(left.value, right.value), span = right.span)
      case (left: AtomicResult[?, ?], right: AtomicResult[?, ?]) =>
        assert(left.operation == right.operation && left.order == right.order && left.scope == right.scope &&
          left.failureOrder == right.failureOrder, s"atomic semantics differ: $left / $right")
        assertEquals(left.operands.size, right.operands.size)
        left.copy(local = left.local.copy(span = right.local.span), target = alignPlace(left.target, right.target),
          operands = left.operands.zip(right.operands).map(align), span = right.span)
      case (left: WarpShuffle[?, ?], right: WarpShuffle[?, ?]) =>
        assert(left.operator == right.operator, s"shuffle operators differ: $left / $right")
        assertEquals(left.width, right.width)
        left.copy(local = left.local.copy(span = right.local.span), mask = align(left.mask, right.mask),
          value = align(left.value, right.value), selector = align(left.selector, right.selector), span = right.span)
      case _ => fail(s"statement shapes differ: $left / $right")
    })

  test("Scala branches snapshots shadowing and conditional expressions exactly match explicit DSL artifacts"):
    val actual = ScalaKernels.branches
    val names = scala.collection.mutable.Queue.from(all(actual.body).collect { case d: LocalDeclaration[?] => d.local.name })
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] =
      local(names.dequeue(), initial)(using summon[CudaType[T]], summon[BlockBuilder], DslSourcePosition(SourceSpan.Unknown))
    val reference = CudaDsl.kernel(actual.name, params(inOut[Int]("data"), output[Int]("saved"),
        output[Int]("target"), value[Int]("count"))) { p =>
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(i < p._4) {
        val total = declare(p._1(i).read)
        val before = declare(total.read).read
        gpuIf(i % literal(2) === literal(0)) { total := total.read + literal(3) } { total := total.read - literal(2) }
        p._1(i) := total.read
        p._2(i) := before
        gpuIf(before < literal(0)) {
          val inner = declare(before + literal(7)).read
          p._3(i) := inner
        } {
          p._3(i) := choose(total.read > literal(0))(total.read)(before)
        }
      }
    }
    assert(names.isEmpty)
    val aligned = reference.copy(ir = reference.ir.copy(signature = actual.signature, body = alignBlock(reference.body, actual.body)))
    assertEquals(actual.ir, aligned.ir)
    assertEquals(EffectAnalysis.block(actual.body), EffectAnalysis.block(aligned.body))
    assertEquals(KernelValidator.validate(actual), KernelValidator.validate(aligned))
    assertEquals(CudaCodegen.generate(actual), CudaCodegen.generate(aligned))

  test("short-circuit boolean expressions retain lazy Conditional IR and exactly match explicit DSL"):
    val actual = ScalaKernels.shortCircuit
    val names = scala.collection.mutable.Queue.from(all(actual.body).collect { case d: LocalDeclaration[?] => d.local.name })
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), output[Int]("target"), value[Int]("count"))) { p =>
      val i = let(names.dequeue(), blockIdx.x * blockDim.x + threadIdx.x)
      when((i < p._3) && ((p._1(i).read !== literal(0)) || (p._1(i).read === literal(0)))) {
        val nonzero = let(names.dequeue(), p._1(i).read !== literal(0))
        p._2(i) := choose(!nonzero)(literal(11))(p._1(i).read + literal(2))
      }
    }
    assert(names.isEmpty)
    val aligned = reference.copy(ir = reference.ir.copy(signature = actual.signature, body = alignBlock(reference.body, actual.body)))
    assertEquals(actual.ir, aligned.ir)
    assertEquals(EffectAnalysis.block(actual.body), EffectAnalysis.block(aligned.body))
    assertEquals(CudaCodegen.generate(actual), CudaCodegen.generate(aligned))

  private def namesOf(kernel: Kernel[?]): scala.collection.mutable.Queue[String] =
    scala.collection.mutable.Queue.from(all(kernel.body).flatMap {
      case declaration: LocalDeclaration[?] => Vector(declaration.local.name)
      case loop: ForLoop => Vector(loop.index.name)
      case _ => Vector.empty
    })

  private def assertReference[Args <: Tuple](actual: Kernel[Args], reference: Kernel[Args]): Unit =
    assertEquals(reference.sharedMemory.size, actual.sharedMemory.size)
    val memory = reference.sharedMemory.zip(actual.sharedMemory).map { (left, right) =>
      left.copy(span = right.span)(using left.rankWitness)
    }
    assertEquals(reference.ir.blockRequirements.size, actual.ir.blockRequirements.size)
    val requirements = reference.ir.blockRequirements.zip(actual.ir.blockRequirements).map { (left, right) =>
      left.copy(span = right.span)
    }
    val aligned = reference.copy(ir = reference.ir.copy(signature = actual.signature,
      sharedMemory = memory, blockRequirements = requirements, body = alignBlock(reference.body, actual.body)))
    assertEquals(actual.ir, aligned.ir)
    assertEquals(EffectAnalysis.block(actual.body), EffectAnalysis.block(aligned.body))
    assertEquals(KernelValidator.validate(actual), KernelValidator.validate(aligned))
    assertEquals(CudaCodegen.generate(actual), CudaCodegen.generate(aligned))

  test("shared exchange exactly matches explicit shared declarations stores loads barriers and effects"):
    val actual = ScalaKernels.sharedExchange
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"), value[Int]("count"))) { p =>
      val tile = sharedArray[Float](actual.sharedMemory.head.name, 64)
      val count = declare(p._3)
      scoped {
        val lane = declare(threadIdx.x)
        val i = declare(blockIdx.x * blockDim.x + lane)
        tile(lane) := choose(i < count)(p._1(i).read)(literal(0.0f))
        barrier()
        when(i < count) { p._2(i) := tile((lane + literal(1)) % literal(64)).read }
      }
    }.requiringBlock(LaunchBlock.x(64))
    assert(names.isEmpty)
    assertReference(actual, reference)
    val effects = EffectAnalysis.block(actual.body)
    assert(effects.readSpaces.contains(EffectMemorySpace.Shared))
    assert(effects.writtenSpaces.contains(EffectMemorySpace.Shared))
    assert(effects.hasBarrier)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("shared reuse exactly matches serial loops and explicit read-before-overwrite barriers"):
    val actual = ScalaKernels.sharedReuse
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), output[Int]("target"),
        value[Int]("count"), value[Int]("rounds"))) { p =>
      val tile = sharedArray[Int](actual.sharedMemory.head.name, 64)
      val lane = declare(threadIdx.x)
      val i = declare(blockIdx.x * blockDim.x + lane)
      tile(lane) := choose(i < p._3)(p._1(i).read)(literal(0))
      barrier()
      val start = declare(literal(0))
      val end = declare(p._4)
      gpuFor(names.dequeue(), start, end) { round =>
        val previous = declare(tile((lane + literal(1)) % literal(64)).read)
        barrier()
        tile(lane) := previous + round
        barrier()
      }
      when(i < p._3) { p._2(i) := tile(lane).read }
    }.requiringBlock(LaunchBlock.x(64))
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("Boolean and Double shared arrays preserve lazy reads and distinct storage"):
    val actual = ScalaKernels.sharedFlags
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Double]("data"), output[Double]("target"),
        value[Int]("count"), value[Boolean]("enabled"))) { p =>
      val flags = sharedArray[Boolean](actual.sharedMemory(0).name, 64)
      val values = sharedArray[Double](actual.sharedMemory(1).name, 64)
      val count = declare(p._3)
      val enabled = declare(p._4)
      scoped {
        val lane = declare(threadIdx.x)
        val i = declare(blockIdx.x * blockDim.x + lane)
        flags(lane) := enabled && i < count
        values(lane) := choose(flags(lane).read)(p._1(i).read)(literal(0.0))
        barrier()
        val neighbor = declare((lane + literal(1)) % literal(64))
        when(i < count) { p._2(i) := choose(flags(neighbor).read)(values(neighbor).read)(literal(-7.0)) }
      }
    }.requiringBlock(LaunchBlock.x(64))
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("rank-2 shared tiles exactly match explicit two-index declarations stores loads and barriers"):
    val actual = ScalaKernels.sharedTile
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"), value[Int]("count"))) { p =>
      val tile = sharedArray2D[Float](actual.sharedMemory.head.name, 2, 32)
      val lane = declare(threadIdx.x)
      val row = declare(lane / literal(32))
      val column = declare(lane % literal(32))
      val i = declare(blockIdx.x * blockDim.x + lane)
      tile(row, column) := choose(i < p._3)(p._1(i).read)(literal(0.0f))
      barrier()
      when(i < p._3) { p._2(i) := tile(row, (column + literal(1)) % literal(32)).read }
    }.requiringBlock(LaunchBlock.x(64))
    assert(names.isEmpty)
    assertReference(actual, reference)
    val effects = EffectAnalysis.block(actual.body)
    assert(effects.readSpaces.contains(EffectMemorySpace.Shared))
    assert(effects.writtenSpaces.contains(EffectMemorySpace.Shared))
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("rank-3 shared cubes exactly match explicit three-index loops and read-before-overwrite barriers"):
    val actual = ScalaKernels.sharedCube
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), output[Int]("target"),
        value[Int]("count"), value[Int]("rounds"))) { p =>
      val cube = sharedArray3D[Int](actual.sharedMemory.head.name, 2, 2, 16)
      val lane = declare(threadIdx.x)
      val layer = declare(lane / literal(32))
      val row = declare((lane / literal(16)) % literal(2))
      val column = declare(lane % literal(16))
      val i = declare(blockIdx.x * blockDim.x + lane)
      cube(layer, row, column) := choose(i < p._3)(p._1(i).read)(literal(0))
      barrier()
      val start = declare(literal(0))
      val end = declare(p._4)
      gpuFor(names.dequeue(), start, end) { round =>
        val previous = declare(cube((layer + literal(1)) % literal(2), row, column).read)
        barrier()
        cube(layer, row, column) := previous + round
        barrier()
      }
      when(i < p._3) { p._2(i) := cube(layer, row, column).read }
    }.requiringBlock(LaunchBlock.x(64))
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("dynamic shared exchange exactly matches the explicit sizeless declaration and launch requirement"):
    val actual = ScalaKernels.dynamicExchange
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"), value[Int]("count"))) { p =>
      val tile = dynamicSharedArray[Float](actual.sharedMemory.head.name)
      val lane = declare(threadIdx.x)
      val i = declare(blockIdx.x * blockDim.x + lane)
      tile(lane) := choose(i < p._3)(p._1(i).read)(literal(0.0f))
      barrier()
      when(i < p._3) { p._2(i) := tile((lane + literal(1)) % literal(64)).read }
    }.requiringBlock(LaunchBlock.x(64))
    assert(names.isEmpty)
    assertReference(actual, reference)
    val generated = CudaCodegen.generate(actual).toOption.get
    assertEquals(generated.launchRequirements.dynamicSharedMemory,
      Some(DynamicSharedMemoryRequirement(elementSizeBytes = 4, elementAlignmentBytes = 4)))
    assert(generated.cudaSource.contains("extern __shared__"))
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("phase exchange exactly matches scoped explicit DSL statements and one trailing barrier"):
    val actual = ScalaKernels.phaseExchange
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"), value[Int]("count"))) { p =>
      val tile = sharedArray[Float](actual.sharedMemory.head.name, 64)
      val count = declare(p._3)
      scoped {
        val lane = declare(threadIdx.x)
        val i = declare(blockIdx.x * blockDim.x + lane)
        scoped {
          val item = declare(choose(i < count)(p._1(i).read)(literal(0.0f)))
          tile(lane) := item
        }
        barrier()
        when(i < count) { p._2(i) := tile((lane + literal(1)) % literal(64)).read }
      }
    }.requiringBlock(LaunchBlock.x(64))
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("repeated phases keep explicit read-before-overwrite barriers and one trailing barrier per round"):
    val actual = ScalaKernels.phaseReuse
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), output[Int]("target"),
        value[Int]("count"), value[Int]("rounds"))) { p =>
      val tile = sharedArray[Int](actual.sharedMemory.head.name, 64)
      val lane = declare(threadIdx.x)
      val i = declare(blockIdx.x * blockDim.x + lane)
      scoped { tile(lane) := choose(i < p._3)(p._1(i).read)(literal(0)) }
      barrier()
      val start = declare(literal(0))
      val end = declare(p._4)
      gpuFor(names.dequeue(), start, end) { round =>
        scoped {
          val previous = declare(tile((lane + literal(1)) % literal(64)).read)
          barrier()
          tile(lane) := previous + round
        }
        barrier()
      }
      when(i < p._3) { p._2(i) := tile(lane).read }
    }.requiringBlock(LaunchBlock.x(64))
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("warp phase exchange exactly matches scoped explicit DSL statements and one trailing warp barrier"):
    val actual = ScalaKernels.warpExchange
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"), value[Int]("count"))) { p =>
      val tile = sharedArray[Float](actual.sharedMemory.head.name, 32)
      val count = declare(p._3)
      scoped {
        val lane = declare(threadIdx.x)
        val i = declare(blockIdx.x * blockDim.x + lane)
        scoped {
          val item = declare(choose(i < count)(p._1(i).read)(literal(0.0f)))
          tile(lane) := item
        }
        warp.sync(literal(UInt.fromBits(-1)))
        when(i < count) { p._2(i) := tile((lane + literal(1)) % literal(32)).read }
      }
    }.requiringBlock(LaunchBlock.x(32))
    assert(names.isEmpty)
    assertReference(actual, reference)
    val effects = EffectAnalysis.block(actual.body)
    assert(effects.readSpaces.contains(EffectMemorySpace.Shared))
    assert(effects.writtenSpaces.contains(EffectMemorySpace.Shared))
    assert(effects.hasWarpBarrier)
    assert(!effects.hasBarrier)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("repeated warp phases keep explicit read-before-overwrite warp barriers per round"):
    val actual = ScalaKernels.warpReuse
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), output[Int]("target"),
        value[Int]("count"), value[Int]("rounds"))) { p =>
      val tile = sharedArray[Int](actual.sharedMemory.head.name, 32)
      val lane = declare(threadIdx.x)
      val i = declare(blockIdx.x * blockDim.x + lane)
      scoped { tile(lane) := choose(i < p._3)(p._1(i).read)(literal(0)) }
      warp.sync(literal(UInt.fromBits(-1)))
      val start = declare(literal(0))
      val end = declare(p._4)
      gpuFor(names.dequeue(), start, end) { round =>
        scoped {
          val previous = declare(tile((lane + literal(1)) % literal(32)).read)
          warp.sync(literal(UInt.fromBits(-1)))
          tile(lane) := previous + round
        }
        warp.sync(literal(UInt.fromBits(-1)))
      }
      when(i < p._3) { p._2(i) := tile(lane).read }
    }.requiringBlock(LaunchBlock.x(32))
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("disjoint warp groups keep their own constant masks under divergent branches"):
    val actual = ScalaKernels.warpGroups
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), output[Int]("target"), value[Int]("count"))) { p =>
      val tile = sharedArray[Int](actual.sharedMemory.head.name, 32)
      val lane = declare(threadIdx.x)
      val i = declare(blockIdx.x * blockDim.x + lane)
      tile(lane) := choose(i < p._3)(p._1(i).read)(literal(-1))
      gpuIf((lane % literal(2)) === literal(0)) {
        warp.sync(literal(UInt.fromBits(0x55555555)))
        when(i < p._3) { p._2(i) := tile((lane + literal(2)) % literal(32)).read }
      } {
        warp.sync(literal(UInt.fromBits(0xaaaaaaaa)))
        when(i < p._3) { p._2(i) := tile((lane + literal(2)) % literal(32)).read }
      }
    }.requiringBlock(LaunchBlock.x(32))
    assert(names.isEmpty)
    assertReference(actual, reference)
    // Divergent lane-parity branches keep the participation warnings as diagnostics, never proofs.
    assertEquals(KernelValidator.validate(actual).warnings.map(_.code),
      Vector.fill(2)(ValidationWarningCode.WarpParticipationMayDiverge))

  test("quoted warp sums exactly match explicit full-width shuffle trees and snapshots"):
    val actual = ScalaKernels.warpSum
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"), value[Int]("count"))) { p =>
      val count = declare(p._3)
      scoped {
        val lane = declare(threadIdx.x)
        val i = declare(blockIdx.x * blockDim.x + lane)
        val item = declare(choose(i < count)(p._1(i).read)(literal(0.0f)))
        // Reuse the staged reduction's own fresh base so derived internal names match exactly.
        val base = names.dequeue().stripSuffix("_input")
        names.dequeueAll(_.startsWith(base))
        val total = declare(warp.reduceSum(base, UInt.fromBits(-1), item, 32))
        when(i < count) { p._2(i) := total }
      }
    }.requiringBlock(LaunchBlock.x(32))
    assert(names.isEmpty)
    assertReference(actual, reference)
    val effects = EffectAnalysis.block(actual.body)
    assert(effects.hasWarpCollective)
    assert(!effects.hasWarpBarrier)
    assert(!effects.hasBarrier)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted warp tree maxima exactly match explicit named conditional shuffle trees"):
    val actual = ScalaKernels.warpTreeMax
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"), value[Int]("count"))) { p =>
      val lane = declare(threadIdx.x)
      val i = declare(blockIdx.x * blockDim.x + lane)
      val item = declare(choose(i < p._3)(p._1(i).read)(literal(-1000.0f)))
      val base = names.dequeue().stripSuffix("_input")
      names.dequeueAll(_.startsWith(base))
      val best = declare(warp.reduceTree(base, UInt.fromBits(-1), item, 32)((a, b) => choose(a > b)(a)(b)))
      when(i < p._3) { p._2(i) := best }
    }.requiringBlock(LaunchBlock.x(32))
    assert(names.isEmpty)
    assertReference(actual, reference)
    val effects = EffectAnalysis.block(actual.body)
    assert(effects.hasWarpCollective)
    assert(!effects.hasBarrier)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted noncommutative width-8 trees preserve subtree order against explicit references"):
    val actual = ScalaKernels.warpTreeDifference
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), output[Int]("target"), value[Int]("count"))) { p =>
      val lane = declare(threadIdx.x)
      val i = declare(blockIdx.x * blockDim.x + lane)
      val item = declare(choose(i < p._3)(p._1(i).read)(literal(0)))
      val base = names.dequeue().stripSuffix("_input")
      names.dequeueAll(_.startsWith(base))
      val folded = declare(warp.reduceTree(base, UInt.fromBits(-1), item, 8)(_ - _))
      when(i < p._3) { p._2(i) := folded }
    }.requiringBlock(LaunchBlock.x(32))
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted half-warp group sums exactly match explicit width-16 shuffle trees"):
    val actual = ScalaKernels.warpGroupSums
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), output[Int]("target"), value[Int]("count"))) { p =>
      val lane = declare(threadIdx.x)
      val i = declare(blockIdx.x * blockDim.x + lane)
      val item = declare(choose(i < p._3)(p._1(i).read)(literal(0)))
      val base = names.dequeue().stripSuffix("_input")
      names.dequeueAll(_.startsWith(base))
      val total = declare(warp.reduceSum(base, UInt.fromBits(-1), item, 16))
      when(i < p._3) { p._2(i) := total }
    }.requiringBlock(LaunchBlock.x(32))
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("repeated quoted width-8 sums rebuild per-round snapshots inside serial loops"):
    val actual = ScalaKernels.warpSumRounds
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Double]("data"), output[Double]("target"),
        value[Int]("count"), value[Int]("rounds"))) { p =>
      val lane = declare(threadIdx.x).read
      val i = declare(blockIdx.x * blockDim.x + lane).read
      val total = declare(literal(0.0))
      val start = declare(literal(0)).read
      val end = declare(p._4).read
      gpuFor(names.dequeue(), start, end) { round =>
        val item = declare(choose(i < p._3)(p._1(i).read)(literal(-0.5))).read
        val base = names.dequeue().stripSuffix("_input")
        names.dequeueAll(_.startsWith(base))
        val sum = declare(warp.reduceSum(base, UInt.fromBits(-1), item, 8)).read
        total := total.read + sum
      }
      when(i < p._3) { p._2(i) := total.read }
    }.requiringBlock(LaunchBlock.x(32))
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted block sums exactly match explicit scratch trees with one launch requirement"):
    val actual = ScalaKernels.blockSum
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"), value[Int]("count"))) { p =>
      val count = declare(p._3)
      val scratch = block.reduction[Float](actual.sharedMemory.head.name, LaunchBlock.x(256))
      scoped {
        val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
        val item = declare(choose(i < count)(p._1(i).read)(literal(0.0f)))
        // Reuse the staged reduction's own result base; its rank let derives from it.
        val base = names.dequeue()
        assertEquals(names.dequeue(), s"${base}_rank")
        val total = declare(scratch.sum(base, item))
        when(i < count) { p._2(i) := total }
      }
    }.requiringBlock(LaunchBlock.x(256))
    assert(names.isEmpty)
    assertReference(actual, reference)
    val effects = EffectAnalysis.block(actual.body)
    assert(effects.hasBarrier)
    assert(effects.readSpaces.contains(EffectMemorySpace.Shared))
    assert(effects.writtenSpaces.contains(EffectMemorySpace.Shared))
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted block maxima exactly match explicit conditional scratch combines"):
    val actual = ScalaKernels.blockTreeMax
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), output[Int]("target"), value[Int]("count"))) { p =>
      val scratch = block.reduction[Int](actual.sharedMemory.head.name, LaunchBlock.x(64))
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      val item = declare(choose(i < p._3)(p._1(i).read)(literal(-1000000)))
      val base = names.dequeue()
      assertEquals(names.dequeue(), s"${base}_rank")
      val best = declare(scratch.reduceTree(base, item)((a, b) => choose(a > b)(a)(b)))
      when(i < p._3) { p._2(i) := best }
    }.requiringBlock(LaunchBlock.x(64))
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("reused quoted block scratch keeps per-call results and trailing publication barriers"):
    val actual = ScalaKernels.blockSumReuse
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Double]("data"), output[Double]("target"), value[Int]("count"))) { p =>
      val scratch = block.reduction[Double](actual.sharedMemory.head.name, LaunchBlock.x(128))
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      val item = declare(choose(i < p._3)(p._1(i).read)(literal(0.25)))
      val sumBase = names.dequeue()
      assertEquals(names.dequeue(), s"${sumBase}_rank")
      val total = declare(scratch.sum(sumBase, item))
      val treeBase = names.dequeue()
      assertEquals(names.dequeue(), s"${treeBase}_rank")
      val smallest = declare(scratch.reduceTree(treeBase, item)((a, b) => choose(a < b)(a)(b)))
      when(i < p._3) { p._2(i) := total - smallest }
    }.requiringBlock(LaunchBlock.x(128))
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted shuffle broadcasts and rotations exactly match explicit direct shuffles"):
    val actual = ScalaKernels.shuffleRotate
    val names = namesOf(actual)
    val shuffleNames = scala.collection.mutable.Queue.from(all(actual.body).collect { case s: WarpShuffle[?, ?] => s.local.name })
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), output[Int]("target"), value[Int]("count"))) { p =>
      val lane = declare(threadIdx.x)
      val i = declare(blockIdx.x * blockDim.x + lane)
      val item = declare(choose(i < p._3)(p._1(i).read)(literal(-7)))
      val full = literal(UInt.fromBits(-1))
      val first = declare(warp.shuffle(shuffleNames.dequeue(), full, item, literal(0), 32))
      val source = declare((lane + literal(1)) % literal(32))
      val next = declare(warp.shuffle(shuffleNames.dequeue(), full, item, source, 32))
      when(i < p._3) { p._2(i) := first + next }
    }.requiringBlock(LaunchBlock.x(32))
    assert(names.isEmpty)
    assert(shuffleNames.isEmpty)
    assertReference(actual, reference)
    val effects = EffectAnalysis.block(actual.body)
    assert(effects.hasWarpCollective)
    assert(!effects.hasBarrier)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted shuffle-up prefix scans exactly match explicit guarded accumulation"):
    val actual = ScalaKernels.shufflePrefix
    val names = namesOf(actual)
    val shuffleNames = scala.collection.mutable.Queue.from(all(actual.body).collect { case s: WarpShuffle[?, ?] => s.local.name })
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"), value[Int]("count"))) { p =>
      val count = declare(p._3).read
      scoped {
        val lane = declare(threadIdx.x).read
        val i = declare(blockIdx.x * blockDim.x + lane).read
        val total = declare(choose(i < count)(p._1(i).read)(literal(0.0f)))
        val full = literal(UInt.fromBits(-1))
        for distance <- Vector(1, 2, 4, 8, 16) do
          val added = declare(warp.shuffleUp(shuffleNames.dequeue(), full, total.read,
            literal(UInt.fromBits(distance)), 32)).read
          when(lane >= literal(distance)) { total := total.read + added }
        when(i < count) { p._2(i) := total.read }
      }
    }.requiringBlock(LaunchBlock.x(32))
    assert(names.isEmpty)
    assert(shuffleNames.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted width-8 down and xor shuffles exactly match explicit segment exchanges"):
    val actual = ScalaKernels.shuffleFold
    val names = namesOf(actual)
    val shuffleNames = scala.collection.mutable.Queue.from(all(actual.body).collect { case s: WarpShuffle[?, ?] => s.local.name })
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Double]("data"), output[Double]("target"), value[Int]("count"))) { p =>
      val lane = declare(threadIdx.x)
      val i = declare(blockIdx.x * blockDim.x + lane)
      val item = declare(choose(i < p._3)(p._1(i).read)(literal(0.5)))
      val full = literal(UInt.fromBits(-1))
      val down = declare(warp.shuffleDown(shuffleNames.dequeue(), full, item, literal(UInt.fromBits(2)), 8))
      val partner = declare(warp.shuffleXor(shuffleNames.dequeue(), full, item, literal(1), 8))
      when(i < p._3) { p._2(i) := down - partner }
    }.requiringBlock(LaunchBlock.x(32))
    assert(names.isEmpty)
    assert(shuffleNames.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted atomic adds exactly match explicit global accumulation statements"):
    val actual = ScalaKernels.atomicHistogram
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), inOut[Int]("bins"), value[Int]("count"))) { p =>
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      when(i < p._3) {
        val bin = declare(((p._1(i).read % literal(8)) + literal(8)) % literal(8))
        atomicAdd(p._2(bin), literal(1))
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted atomic fetch adds exactly match explicit named cursor reservations"):
    val actual = ScalaKernels.atomicCompact
    val names = namesOf(actual)
    val resultNames = scala.collection.mutable.Queue.from(all(actual.body).collect { case a: AtomicFetchAdd[?, ?] => a.local.name })
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("packed"),
        inOut[Int]("cursor"), value[Int]("count"))) { p =>
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      when((i < p._4) && (p._1(i).read > literal(0.0f))) {
        val slot = declare(atomicFetchAdd(resultNames.dequeue(), p._3(literal(0)), literal(1)))
        p._2(slot) := p._1(i).read
      }
    }
    assert(names.isEmpty)
    assert(resultNames.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted shared atomic adds exactly match explicit tile accumulation with barriers"):
    val actual = ScalaKernels.atomicSharedSum
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("totals"), value[Int]("count"))) { p =>
      val tile = sharedArray[Float](actual.sharedMemory.head.name, 1)
      val count = declare(p._3)
      scoped {
        val lane = declare(threadIdx.x)
        val i = declare(blockIdx.x * blockDim.x + lane)
        scoped { when(lane === literal(0)) { tile(literal(0)) := literal(0.0f) } }
        barrier()
        val item = declare(choose(i < count)(p._1(i).read)(literal(0.0f)))
        atomicAdd(tile(literal(0)), item)
        barrier()
        when(lane === literal(0)) { p._2(blockIdx.x) := tile(literal(0)).read }
      }
    }.requiringBlock(LaunchBlock.x(64))
    assert(names.isEmpty)
    assertReference(actual, reference)
    val effects = EffectAnalysis.block(actual.body)
    assert(effects.writtenSpaces.contains(EffectMemorySpace.Shared))
    assert(effects.hasBarrier)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted scoped flag handshakes exactly match explicit release stores and acquire loads"):
    val actual = ScalaKernels.scopedFlag
    val names = namesOf(actual)
    val resultNames = scala.collection.mutable.Queue.from(all(actual.body).collect { case a: AtomicResult[?, ?] => a.local.name })
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), inOut[Int]("cell"),
        inOut[Int]("flag"), output[Int]("out"), value[Int]("count"))) { p =>
      val lane = declare(threadIdx.x)
      val i = declare(blockIdx.x * blockDim.x + lane)
      when(lane === literal(0)) {
        p._2(blockIdx.x) := choose(i < p._5)(p._1(i).read)(literal(-5))
        atomic.device(p._3(blockIdx.x)).store(literal(1), MemoryOrder.Release)
      }
      barrier()
      val ready = declare(atomic.device(p._3(blockIdx.x)).load(resultNames.dequeue(), MemoryOrder.Acquire))
      when(i < p._5) { p._4(i) := choose(ready === literal(1))(p._2(blockIdx.x).read)(literal(-9)) }
    }
    assert(names.isEmpty)
    assert(resultNames.isEmpty)
    assertReference(actual, reference)
    val effects = EffectAnalysis.block(actual.body)
    assert(effects.hasBarrier)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted scoped exchanges and fetch subtractions exactly match explicit named results"):
    val actual = ScalaKernels.scopedExchange
    val names = namesOf(actual)
    val resultNames = scala.collection.mutable.Queue.from(all(actual.body).collect { case a: AtomicResult[?, ?] => a.local.name })
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), inOut[Int]("cells"),
        output[Int]("out"), value[Int]("count"))) { p =>
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      when(i < p._4) {
        val previous = declare(atomic.device(p._2(i)).exchange(resultNames.dequeue(), p._1(i).read, MemoryOrder.Relaxed))
        val before = declare(atomic.device(p._2(i)).fetchSub(resultNames.dequeue(), previous, MemoryOrder.Relaxed))
        p._3(i) := previous + before
      }
    }
    assert(names.isEmpty)
    assert(resultNames.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted block-scope shared counters exactly match explicit scoped stores adds and loads"):
    val actual = ScalaKernels.scopedSharedCounter
    val names = namesOf(actual)
    val resultNames = scala.collection.mutable.Queue.from(all(actual.body).collect { case a: AtomicResult[?, ?] => a.local.name })
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Double]("data"), output[Double]("totals"), value[Int]("count"))) { p =>
      val tile = sharedArray[Double](actual.sharedMemory.head.name, 1)
      val count = declare(p._3)
      scoped {
        val lane = declare(threadIdx.x)
        val i = declare(blockIdx.x * blockDim.x + lane)
        scoped { when(lane === literal(0)) { atomic.block(tile(literal(0))).store(literal(0.0), MemoryOrder.Relaxed) } }
        barrier()
        val item = declare(choose(i < count)(p._1(i).read)(literal(0.25)))
        val before = declare(atomic.block(tile(literal(0))).fetchAdd(resultNames.dequeue(), item, MemoryOrder.Relaxed))
        barrier()
        val total = declare(atomic.block(tile(literal(0))).load(resultNames.dequeue(), MemoryOrder.Acquire))
        when(lane === literal(0)) { p._2(blockIdx.x) := total + before * literal(0.0) }
      }
    }.requiringBlock(LaunchBlock.x(64))
    assert(names.isEmpty)
    assert(resultNames.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted scoped minima and maxima exactly match explicit integral fetch results"):
    val actual = ScalaKernels.scopedBounds
    val names = namesOf(actual)
    val resultNames = scala.collection.mutable.Queue.from(all(actual.body).collect { case a: AtomicResult[?, ?] => a.local.name })
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), inOut[Int]("floors"),
        inOut[Int]("ceilings"), output[Int]("out"), value[Int]("count"))) { p =>
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      when(i < p._5) {
        val belowOld = declare(atomic.device(p._2(i)).fetchMin(resultNames.dequeue(), p._1(i).read, MemoryOrder.Relaxed))
        val aboveOld = declare(atomic.device(p._3(i)).fetchMax(resultNames.dequeue(), p._1(i).read, MemoryOrder.Relaxed))
        p._4(i) := belowOld + aboveOld
      }
    }
    assert(names.isEmpty)
    assert(resultNames.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted scoped bitwise operations exactly match explicit integral fetch results"):
    val actual = ScalaKernels.scopedBitmask
    val names = namesOf(actual)
    val resultNames = scala.collection.mutable.Queue.from(all(actual.body).collect { case a: AtomicResult[?, ?] => a.local.name })
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), inOut[Int]("masks"),
        output[Int]("andOld"), output[Int]("orOld"), output[Int]("xorOld"), value[Int]("count"))) { p =>
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      when(i < p._6) {
        val cleared = declare(atomic.device(p._2(i)).fetchAnd(resultNames.dequeue(), p._1(i).read, MemoryOrder.Relaxed))
        val merged = declare(atomic.device(p._2(i)).fetchOr(resultNames.dequeue(), literal(5), MemoryOrder.Relaxed))
        val flipped = declare(atomic.device(p._2(i)).fetchXor(resultNames.dequeue(), literal(3), MemoryOrder.Relaxed))
        p._3(i) := cleared
        p._4(i) := merged
        p._5(i) := flipped
      }
    }
    assert(names.isEmpty)
    assert(resultNames.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted scoped compare exchanges exactly match explicit success and failure orders"):
    val actual = ScalaKernels.scopedClaim
    val names = namesOf(actual)
    val resultNames = scala.collection.mutable.Queue.from(all(actual.body).collect { case a: AtomicResult[?, ?] => a.local.name })
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), inOut[Int]("cells"),
        inOut[Int]("winners"), output[Int]("out"), value[Int]("count"))) { p =>
      val gate = sharedArray[Int](actual.sharedMemory.head.name, 1)
      val lane = declare(threadIdx.x)
      val i = declare(blockIdx.x * blockDim.x + lane)
      scoped { when(lane === literal(0)) { atomic.block(gate(literal(0))).store(literal(0), MemoryOrder.Relaxed) } }
      barrier()
      val ticket = declare(atomic.block(gate(literal(0))).compareExchange(resultNames.dequeue(),
        literal(0), literal(1), MemoryOrder.AcquireRelease, MemoryOrder.Acquire))
      when(ticket === literal(0)) {
        val slot = declare(atomic.device(p._3(blockIdx.x)).fetchAdd(resultNames.dequeue(), literal(1), MemoryOrder.Relaxed))
        p._4(p._5 + literal(31)) := slot
      }
      when(i < p._5) {
        val current = declare(p._2(i).read)
        val expected = declare(choose(i % literal(2) === literal(0))(current)(current + literal(1)))
        val witnessed = declare(atomic.block(p._2(i)).compareExchange(resultNames.dequeue(),
          expected, p._1(i).read, MemoryOrder.Relaxed, MemoryOrder.Relaxed))
        p._4(i) := witnessed
      }
    }.requiringBlock(LaunchBlock.x(64))
    assert(names.isEmpty)
    assert(resultNames.isEmpty)
    assertReference(actual, reference)
    val casResults = all(actual.body).collect { case a: AtomicResult[?, ?] if a.operation == AtomicOperation.CompareExchange => a }
    assertEquals(casResults.map(_.failureOrder), Vector(Some(MemoryOrder.Acquire), Some(MemoryOrder.Relaxed)))
    val effects = EffectAnalysis.block(actual.body)
    assert(effects.hasBarrier)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted activation math exactly matches explicit rsqrt and tanh staging"):
    val actual = ScalaKernels.mathActivation
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"),
        value[Float]("mean"), value[Float]("variance"), value[Int]("count"))) { p =>
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      when(i < p._5) {
        val scale = declare(rsqrt(p._4 + literal(0.00001f)))
        p._2(i) := tanh((p._1(i).read - p._3) * scale)
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted logistic math exactly matches explicit exp and log staging on Doubles"):
    val actual = ScalaKernels.mathLogistic
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Double]("data"), output[Double]("sigmoid"),
        output[Double]("logs"), value[Int]("count"))) { p =>
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      when(i < p._4) {
        p._2(i) := literal(1.0) / (literal(1.0) + exp(literal(0.0) - p._1(i).read))
        p._3(i) := log(p._1(i).read * p._1(i).read + literal(1.0))
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted distance math exactly matches explicit sqrt staging with conditional log branches"):
    val actual = ScalaKernels.mathDistance
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("xs"), input[Float]("ys"),
        output[Float]("out"), value[Float]("cutoff"), value[Int]("count"))) { p =>
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      when(i < p._5) {
        val radius = declare(sqrt(p._1(i).read * p._1(i).read + p._2(i).read * p._2(i).read))
        p._3(i) := choose(radius > p._4)(radius)(log(radius + literal(1.0f)))
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted shifts and complement exactly match explicit signed-shift and XOR staging"):
    val actual = ScalaKernels.bitPack
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), output[Int]("packed"),
        value[Int]("rotate"), value[Int]("count"))) { p =>
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      when(i < p._4) {
        val rotated = declare((p._1(i).read << p._3) | (p._1(i).read >>> (literal(32) - p._3)))
        val arithmetic = declare(p._1(i).read >> literal(2))
        p._2(i) := rotated ^ ~arithmetic
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted Float and Double negations exactly match explicit minus-one multiplication"):
    val actual = ScalaKernels.negateBlend
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("floats"), output[Float]("outF"),
        input[Double]("doubles"), output[Double]("outD"), value[Float]("weight"), value[Int]("count"))) { p =>
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      when(i < p._6) {
        p._2(i) := literal(-1.0f) * p._1(i).read * p._5 + literal(-1.0f) * (p._1(i).read - p._5)
        p._4(i) := literal(-1.0) * p._3(i).read * literal(0.5) + literal(-1.0) * (p._3(i).read * p._3(i).read)
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted conversions exactly match explicit convert staging with nearest-even policies"):
    val actual = ScalaKernels.convertBlend
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("ints"), input[Double]("doubles"),
        output[Float]("outF"), output[Double]("outD"), value[Int]("count"))) { p =>
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      when(i < p._5) {
        val widened = declare(convert.i32ToF64(p._1(i).read))
        val shrunk = declare(convert.f64ToF32(p._2(i).read, RoundingMode.NearestEven))
        p._3(i) := convert.i32ToF32(p._1(i).read, RoundingMode.NearestEven) * literal(0.5f) + shrunk
        p._4(i) := widened + p._2(i).read + convert.f32ToF64(shrunk)
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted local arrays exactly match explicit thread-local declarations and element accesses"):
    val actual = ScalaKernels.localWindow
    val names = namesOf(actual)
    val arrayNames = scala.collection.mutable.Queue.from(all(actual.body).collect { case d: LocalArrayDeclaration[?] => d.array.name })
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"),
        value[Int]("count"))) { p =>
      val window = localArray[Float](arrayNames.dequeue(), 4)
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      when(i < p._3) {
        window(literal(0)) := p._1(i).read
        window(literal(1)) := window(literal(0)).read * literal(0.5f)
        window(literal(2)) := window(literal(1)).read + literal(1.0f)
        val pick = declare((i % literal(2)) + literal(1))
        window(literal(3)) := window(pick).read
        val slot = declare(i % literal(3))
        window(slot) := window(slot).read + literal(2.0f)
        p._2(i) := window(literal(0)).read + window(literal(1)).read + window(literal(2)).read + window(literal(3)).read
      }
    }
    assert(names.isEmpty)
    assert(arrayNames.isEmpty)
    assertReference(actual, reference)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  private def assertLowPrecisionReference[Args <: Tuple](actual: Kernel[Args], reference: Kernel[Args]): Unit =
    assertReference(actual, reference)
    assertEquals(actual.params, reference.params)
    assertEquals(actual.signature.abiDescriptors, reference.signature.abiDescriptors)
    assertEquals(KernelValidator.validate(actual).warnings, Vector.empty)

  test("quoted F16 scaling exactly matches the explicit load widen compute narrow store kernel"):
    val actual = ScalaKernels.scaleHalf
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float16]("w"), output[Float16]("out"),
        value[Float]("scale"), value[Int]("n"))) { p =>
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      when(i < p._4) {
        val x = declare(convert.f16ToF32(p._1(i).read))
        p._2(i) := convert.f32ToF16(x * p._3)
      }
    }
    assert(names.isEmpty)
    assertLowPrecisionReference(actual, reference)

  test("quoted BF16 scaling exactly matches the explicit load widen compute narrow store kernel"):
    val actual = ScalaKernels.scaleBrain
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[BFloat16]("w"), output[BFloat16]("out"),
        value[Float]("scale"), value[Int]("n"))) { p =>
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      when(i < p._4) {
        val x = declare(convert.bf16ToF32(p._1(i).read))
        p._2(i) := convert.f32ToBF16(x * p._3)
      }
    }
    assert(names.isEmpty)
    assertLowPrecisionReference(actual, reference)

  test("quoted mixed BF16 and F16 tanh exactly matches explicit Convert nodes, never accumulator widening"):
    val actual = ScalaKernels.mixedTanh
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[BFloat16]("w"), input[Float16]("a"),
        output[Float16]("out"), value[Int]("n"))) { p =>
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      when(i < p._4) {
        val product = declare(convert.bf16ToF32(p._1(i).read) * convert.f16ToF32(p._2(i).read))
        p._3(i) := convert.f32ToF16(tanh(product))
      }
    }
    assert(names.isEmpty)
    assertLowPrecisionReference(actual, reference)

  test("quoted F16 shared tiles exactly match explicit 16-bit shared stores barriers and widened neighbour reads"):
    val actual = ScalaKernels.halfTile
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float16]("w"), output[Float16]("out"),
        value[Float]("scale"), value[Int]("n"))) { p =>
      val tile = sharedArray[Float16](actual.sharedMemory.head.name, 64)
      val lane = declare(threadIdx.x)
      val i = declare(blockIdx.x * blockDim.x + lane)
      tile(lane) := convert.f32ToF16(choose(i < p._4)(convert.f16ToF32(p._1(i).read) * p._3)(literal(0.0f)))
      barrier()
      when(i < p._4) {
        p._2(i) := convert.f32ToF16(convert.f16ToF32(tile((lane + literal(1)) % literal(64)).read) + literal(0.5f))
      }
    }.requiringBlock(LaunchBlock.x(64))
    assert(names.isEmpty)
    assertLowPrecisionReference(actual, reference)
    assert(CudaCodegen.generate(actual).toOption.get.cudaSource.contains("__shared__ __half "))

  test("quoted BF16 dynamic shared storage exactly matches the explicit declaration and a two-byte launch requirement"):
    val actual = ScalaKernels.brainDynamic
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[BFloat16]("w"), output[BFloat16]("out"),
        value[Float]("bias"), value[Int]("n"))) { p =>
      val tile = dynamicSharedArray[BFloat16](actual.sharedMemory.head.name)
      val lane = declare(threadIdx.x)
      val i = declare(blockIdx.x * blockDim.x + lane)
      tile(lane) := convert.f32ToBF16(choose(i < p._4)(convert.bf16ToF32(p._1(i).read) + p._3)(literal(0.0f)))
      barrier()
      when(i < p._4) {
        p._2(i) := convert.f32ToBF16(convert.bf16ToF32(tile((lane + literal(1)) % literal(64)).read) * literal(0.5f))
      }
    }.requiringBlock(LaunchBlock.x(64))
    assert(names.isEmpty)
    assertLowPrecisionReference(actual, reference)
    val generated = CudaCodegen.generate(actual).toOption.get
    assertEquals(generated.launchRequirements.dynamicSharedMemory,
      Some(DynamicSharedMemoryRequirement(elementSizeBytes = 2, elementAlignmentBytes = 2)))
    assert(generated.cudaSource.contains("extern __shared__ __align__(2) __nv_bfloat16 "))

  test("quoted F16 local arrays exactly match explicit thread-local 16-bit declarations and element accesses"):
    val actual = ScalaKernels.halfWindow
    val names = namesOf(actual)
    val arrayNames = scala.collection.mutable.Queue.from(all(actual.body).collect { case d: LocalArrayDeclaration[?] => d.array.name })
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float16]("w"), output[Float16]("out"),
        value[Int]("n"))) { p =>
      val window = localArray[Float16](arrayNames.dequeue(), 2)
      val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
      when(i < p._3) {
        window(literal(0)) := convert.f32ToF16(convert.f16ToF32(p._1(i).read) * literal(0.5f))
        window(literal(1)) := convert.f32ToF16(convert.f16ToF32(window(literal(0)).read) + literal(1.0f))
        val slot = declare(i % literal(2))
        p._2(i) := convert.f32ToF16(convert.f16ToF32(window(slot).read) + convert.f16ToF32(window(literal(1) - slot).read))
      }
    }
    assert(names.isEmpty)
    assert(arrayNames.isEmpty)
    assertLowPrecisionReference(actual, reference)

  test("quoted rank-2 and rank-3 16-bit shared reads and BF16 local arrays exactly match explicit index order"):
    val actual = ScalaKernels.stagedPlanes
    val names = namesOf(actual)
    val arrayNames = scala.collection.mutable.Queue.from(all(actual.body).collect { case d: LocalArrayDeclaration[?] => d.array.name })
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, params(input[Float16]("w"), output[Float16]("out"),
        value[Float]("scale"), value[Int]("n"))) { p =>
      val plane = sharedArray2D[BFloat16](actual.sharedMemory(0).name, 2, 32)
      val cube = sharedArray3D[Float16](actual.sharedMemory(1).name, 2, 2, 16)
      val window = localArray[BFloat16](arrayNames.dequeue(), 2)
      val lane = declare(threadIdx.x)
      val i = declare(blockIdx.x * blockDim.x + lane)
      plane(lane / literal(32), lane % literal(32)) :=
        convert.f32ToBF16(choose(i < p._4)(convert.f16ToF32(p._1(i).read) * p._3)(literal(0.0f)))
      cube(lane / literal(32), (lane / literal(16)) % literal(2), lane % literal(16)) :=
        convert.f32ToF16(choose(i < p._4)(convert.f16ToF32(p._1(i).read) + literal(1.0f))(literal(0.0f)))
      barrier()
      when(i < p._4) {
        window(literal(0)) := convert.f32ToBF16(convert.bf16ToF32(
          plane(literal(1) - lane / literal(32), literal(31) - lane % literal(32)).read))
        window(literal(1)) := convert.f32ToBF16(convert.f16ToF32(cube(literal(1) - lane / literal(32),
          literal(1) - (lane / literal(16)) % literal(2), literal(15) - lane % literal(16)).read))
        p._2(i) := convert.f32ToF16(convert.bf16ToF32(window(i % literal(2)).read))
      }
    }.requiringBlock(LaunchBlock.x(64))
    assert(names.isEmpty)
    assert(arrayNames.isEmpty)
    assertEquals(actual.sharedMemory.map(_.valueType), Vector(BF16, F16))
    assertLowPrecisionReference(actual, reference)

  test("quoted row loops exactly match ordered explicit DSL loops and bound snapshots"):
    val actual = ScalaKernels.rowSum
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"),
        value[Int]("rows"), value[Int]("columns"))) { p =>
      val rows = declare(p._3).read
      val columns = declare(p._4).read
      scoped {
        val row = declare(blockIdx.x * blockDim.x + threadIdx.x).read
        when(row < rows) {
          val total = declare(literal(0.0f))
          val start = declare(literal(0)).read
          val end = declare(columns).read
          gpuFor(names.dequeue(), start, end) { column =>
            val item = declare(p._1(row * columns + column).read).read
            total := total.read + item
          }
          p._2(row) := total.read
        }
      }
    }
    assert(names.isEmpty, actual.ir.toString)
    assertReference(actual, reference)

  test("quoted mutable range bounds exactly match snapshots rather than live loop bounds"):
    val actual = ScalaKernels.rangeBounds
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(output[Int]("visits"), output[Int]("last"),
        value[Int]("count"), value[Int]("from"), value[Int]("until"))) { p =>
      val lane = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(lane < p._3) {
        val begin = declare(p._4)
        val end = declare(p._5)
        val visits = declare(literal(0))
        val last = declare(literal(123))
        val capturedBegin = declare(begin.read).read
        val capturedEnd = declare(end.read).read
        gpuFor(names.dequeue(), capturedBegin, capturedEnd) { index =>
          val snapshot = declare(index).read
          visits := visits.read + literal(1)
          last := snapshot
          begin := literal(0)
          end := literal(0)
        }
        p._1(lane) := visits.read
        p._2(lane) := last.read
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("quoted nested ranges exactly match per-iteration snapshots and independent shadowed indices"):
    val actual = ScalaKernels.nestedRanges
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), output[Int]("target"),
        value[Int]("count"), value[Int]("rounds"))) { p =>
      val lane = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(lane < p._3) {
        val total = declare(p._1(lane).read)
        val outerStart = declare(literal(0)).read
        val outerEnd = declare(p._4).read
        gpuFor(names.dequeue(), outerStart, outerEnd) { outer =>
          val before = declare(total.read).read
          val innerStart = declare(literal(0)).read
          val innerEnd = declare(outer).read
          gpuFor(names.dequeue(), innerStart, innerEnd) { inner =>
            val previous = declare(total.read).read
            total := previous + before + inner
          }
        }
        p._2(lane) := total.read
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("quoted range guards exactly match lazy nested branches without speculative loads"):
    val actual = ScalaKernels.guardedRows
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"),
        value[Int]("rows"), value[Int]("columns"), value[Float]("threshold"))) { p =>
      val row = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(row < p._3) {
        val total = declare(literal(0.0f))
        val start = declare(literal(-1)).read
        val end = declare(p._4 + literal(1)).read
        gpuFor(names.dequeue(), start, end) { column =>
          when(column >= literal(0)) {
            when(column < p._4) {
              when(p._1(row * p._4 + column).read > p._5) {
                val item = declare(p._1(row * p._4 + column).read).read
                total := total.read + item
              }
            }
          }
        }
        p._2(row) := total.read
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("quoted withFilter guards read live state while loop bounds remain captured"):
    val actual = ScalaKernels.guardedState
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), output[Int]("target"),
        value[Int]("count"), value[Int]("from"), value[Int]("until"))) { p =>
      val lane = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(lane < p._3) {
        val total = declare(p._1(lane).read)
        val begin = declare(p._4)
        val end = declare(p._5)
        val capturedBegin = declare(begin.read).read
        val capturedEnd = declare(end.read).read
        gpuFor(names.dequeue(), capturedBegin, capturedEnd) { index =>
          when(index >= total.read) {
            when(index % literal(2) === literal(0)) {
              val before = declare(total.read).read
              total := before + index + literal(1)
              begin := literal(0)
              end := literal(0)
            }
          }
        }
        p._2(lane) := total.read
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("quoted guarded nested generators and index shadows exactly match lexical loop structure"):
    val actual = ScalaKernels.nestedGuards
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), output[Int]("target"),
        value[Int]("count"), value[Int]("rounds"))) { p =>
      val lane = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(lane < p._3) {
        val total = declare(p._1(lane).read)
        val start = declare(literal(0)).read
        val end = declare(p._4).read
        gpuFor(names.dequeue(), start, end) { outer =>
          when(outer % literal(2) === literal(0)) {
            val innerStart = declare(literal(-1)).read
            val innerEnd = declare(outer + literal(1)).read
            gpuFor(names.dequeue(), innerStart, innerEnd) { inner =>
              when(inner >= literal(0)) {
                when(inner < outer) {
                  val before = declare(total.read).read
                  total := before + outer + inner
                }
              }
            }
          }
        }
        val secondStart = declare(literal(0)).read
        val secondEnd = declare(p._4).read
        gpuFor(names.dequeue(), secondStart, secondEnd) { outer =>
          when(outer > literal(0)) {
            val innerStart = declare(literal(0)).read
            val innerEnd = declare(outer).read
            gpuFor(names.dequeue(), innerStart, innerEnd) { inner =>
              when(inner % literal(2) === literal(0)) { total := total.read + inner }
            }
          }
        }
        p._2(lane) := total.read
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("staged yield guards and map snapshots exactly match independent ordered DSL loops"):
    val actual = ScalaKernels.yieldRows
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"),
        value[Int]("rows"), value[Int]("columns"), value[Float]("threshold"))) { p =>
      val row = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(row < p._3) {
        val total = declare(literal(0.0f))
        val start = declare(literal(-1)).read
        val end = declare(p._4 + literal(1)).read
        gpuFor(names.dequeue(), start, end) { column =>
          when(column >= literal(0)) {
            when(column < p._4) {
              val item = declare(p._1(row * p._4 + column).read).read
              when(item > p._5) {
                val doubled = declare(item * literal(2.0f)).read
                total := total.read + doubled
              }
            }
          }
        }
        p._2(row) := total.read
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("reused yield plans retain construction bounds and snapshot each mapped item before stores"):
    val actual = ScalaKernels.yieldReuse
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(inOut[Int]("data"), output[Int]("target"),
        value[Int]("count"), value[Int]("from"), value[Int]("until"))) { p =>
      val lane = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(lane < p._3) {
        val begin = declare(p._4)
        val end = declare(p._5)
        val bias = declare(literal(0))
        val total = declare(literal(0))
        val capturedStart = declare(begin.read).read
        val capturedEnd = declare(end.read).read
        begin := literal(0)
        end := literal(0)
        bias := literal(1)
        def visit()(using BlockBuilder): Unit =
          gpuFor(names.dequeue(), capturedStart, capturedEnd) { index =>
            when(index % literal(2) === literal(0)) {
              val item = declare(p._1(lane).read + index + bias.read).read
              p._1(lane) := item + literal(1)
              total := total.read + (item + item)
            }
          }
        visit()
        bias := literal(3)
        visit()
        p._2(lane) := total.read
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("nested traversal plans preserve lexical map captures live guards and terminal shadows"):
    val actual = ScalaKernels.yieldNested
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Int]("data"), output[Int]("target"),
        value[Int]("count"), value[Int]("rounds"))) { p =>
      val lane = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(lane < p._3) {
        val total = declare(p._1(lane).read)
        val start = declare(literal(0)).read
        val end = declare(p._4).read
        gpuFor(names.dequeue(), start, end) { outer =>
          val before = declare(total.read).read
          val innerStart = declare(literal(0)).read
          val innerEnd = declare(outer).read
          gpuFor(names.dequeue(), innerStart, innerEnd) { index =>
            val item = declare(index + before).read
            when(item >= total.read) {
              val mapped = declare(item + outer).read
              total := total.read + mapped
            }
          }
        }
        p._2(lane) := total.read
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("ordered guarded Float folds exactly match seed snapshots and serial updates"):
    val actual = ScalaKernels.foldRows
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"),
        value[Int]("rows"), value[Int]("columns"), value[Float]("threshold"), value[Float]("seed"))) { p =>
      val row = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(row < p._3) {
        val start = declare(literal(-1)).read
        val end = declare(p._4 + literal(1)).read
        val accumulator = declare(p._6)
        gpuFor(names.dequeue(), start, end) { column =>
          when(column >= literal(0)) {
            when(column < p._4) {
              val item = declare(p._1(row * p._4 + column).read).read
              when(item > p._5) {
                val doubled = declare(item * literal(2.0f)).read
                accumulator := accumulator.read - doubled
              }
            }
          }
        }
        val total = declare(accumulator.read).read
        p._2(row) := total
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("reused ordered folds independently capture seeds live maps and saved earlier results"):
    val actual = ScalaKernels.foldReuse
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(inOut[Int]("data"), output[Int]("target"),
        value[Int]("count"), value[Int]("from"), value[Int]("until"))) { p =>
      val lane = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(lane < p._3) {
        val begin = declare(p._4)
        val end = declare(p._5)
        val bias = declare(literal(0))
        val capturedStart = declare(begin.read).read
        val capturedEnd = declare(end.read).read
        begin := literal(0)
        end := literal(0)
        bias := literal(1)
        val firstState = declare(p._1(lane).read)
        gpuFor(names.dequeue(), capturedStart, capturedEnd) { index =>
          when(index % literal(2) === literal(0)) {
            val item = declare(p._1(lane).read + index + bias.read).read
            firstState := firstState.read - item - item
          }
        }
        val first = declare(firstState.read).read
        p._1(lane) := first
        bias := literal(3)
        val secondState = declare(first + literal(1))
        gpuFor(names.dequeue(), capturedStart, capturedEnd) { index =>
          when(index % literal(2) === literal(0)) {
            val item = declare(p._1(lane).read + index + bias.read).read
            secondState := choose(item > secondState.read)(item)(secondState.read - item)
          }
        }
        val second = declare(secondState.read)
        second := second.read + first
        p._2(lane) := second.read
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("nested Boolean and Double folds preserve independent primitive states lexical shadows and refresh"):
    val actual = ScalaKernels.foldNested
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Double]("data"), output[Double]("target"),
        value[Int]("count"), value[Int]("rounds"), value[Boolean]("enabled"))) { p =>
      val lane = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(lane < p._3) {
        val total = declare(p._1(lane).read)
        val start = declare(literal(0)).read
        val end = declare(p._4).read
        gpuFor(names.dequeue(), start, end) { outer =>
          val before = declare(total.read).read
          val innerStart = declare(literal(0)).read
          val innerEnd = declare(outer).read
          val acceptedState = declare(p._5)
          gpuFor(names.dequeue(), innerStart, innerEnd) { index =>
            val item = declare(index + literal(1)).read
            acceptedState := acceptedState.read || (item % literal(2) === literal(0))
          }
          val accepted = declare(acceptedState.read).read
          val nextState = declare(before)
          gpuFor(names.dequeue(), innerStart, innerEnd) { index =>
            val item = declare(index + literal(1)).read
            nextState := choose(accepted)(nextState.read / literal(2.0))(nextState.read - literal(1.0))
          }
          val next = declare(nextState.read)
          next := next.read + literal(0.25)
          total := next.read
        }
        p._2(lane) := total.read
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("flatMap inner bounds and loads remain inside outer guards with one ordered Float state"):
    val actual = ScalaKernels.flatMapRows
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), input[Int]("lengths"),
        output[Float]("target"), value[Int]("rows"), value[Int]("columns"),
        value[Float]("threshold"))) { p =>
      val row = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(row < p._4) {
        val start = declare(literal(-1)).read
        val end = declare(p._5 + literal(1)).read
        val state = declare(literal(7.0f))
        gpuFor(names.dequeue(), start, end) { column =>
          when(column >= literal(0)) {
            when(column < p._5) {
              val innerStart = declare(literal(0)).read
              val innerEnd = declare(p._2(column).read).read
              gpuFor(names.dequeue(), innerStart, innerEnd) { inner =>
                when(inner % literal(2) === literal(0)) {
                  val item = declare(p._1(row * p._5 + column).read +
                    choose(inner === literal(0))(literal(0.0f))(literal(0.5f))).read
                  when(item > p._6) {
                    val doubled = declare(item * literal(2.0f)).read
                    state := state.read - doubled
                  }
                }
              }
            }
          }
        }
        val total = declare(state.read).read
        p._3(row) := total
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("reused flatMap snapshots outer values and each inner bound while retaining live terminal captures"):
    val actual = ScalaKernels.flatMapReuse
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(inOut[Int]("data"), output[Int]("target"),
        value[Int]("count"), value[Int]("from"), value[Int]("until"))) { p =>
      val lane = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(lane < p._3) {
        val begin = declare(p._4)
        val end = declare(p._5)
        val limit = declare(literal(3))
        val total = declare(literal(0))
        val start = declare(begin.read).read
        val stop = declare(end.read).read
        begin := literal(0)
        end := literal(0)
        gpuFor(names.dequeue(), start, stop) { outer =>
          when(outer % literal(2) === literal(0)) {
            val mapped = declare(p._1(lane).read + outer).read
            val innerStart = declare(literal(0)).read
            val innerEnd = declare(limit.read).read
            gpuFor(names.dequeue(), innerStart, innerEnd) { inner =>
              val item = declare(mapped + inner).read
              when(item >= literal(0)) {
                p._1(lane) := item + literal(1)
                total := total.read + (item + item)
                limit := literal(1)
              }
            }
          }
        }
        limit := literal(2)
        val state = declare(total.read)
        gpuFor(names.dequeue(), start, stop) { outer =>
          when(outer % literal(2) === literal(0)) {
            val mapped = declare(p._1(lane).read + outer).read
            val innerStart = declare(literal(0)).read
            val innerEnd = declare(limit.read).read
            gpuFor(names.dequeue(), innerStart, innerEnd) { inner =>
              val item = declare(mapped + inner).read
              when(item >= literal(0)) { state := state.read - item }
            }
          }
        }
        val result = declare(state.read).read
        p._2(lane) := result
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("chained flatMap reuses captured inner plans and keeps nested shadows and Boolean Double states"):
    val actual = ScalaKernels.flatMapNested
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Double]("data"), output[Double]("target"),
        value[Int]("count"), value[Int]("rounds"), value[Boolean]("enabled"))) { p =>
      val lane = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(lane < p._3) {
        val start = declare(literal(0)).read
        val end = declare(p._4).read
        val fixedStart = declare(literal(0)).read
        val fixedEnd = declare(literal(2)).read
        def visit(consume: Expr[Boolean] => BlockBuilder ?=> Unit)(using BlockBuilder): Unit =
          gpuFor(names.dequeue(), start, end) { outer =>
            gpuFor(names.dequeue(), fixedStart, fixedEnd) { inner =>
              val mapped = declare(outer + inner).read
              val innerStart = declare(literal(0)).read
              val innerEnd = declare(mapped).read
              gpuFor(names.dequeue(), innerStart, innerEnd) { index =>
                val item = declare(index + literal(1)).read
                val flag = declare(choose(item % literal(2) === literal(0))(p._5)(!p._5)).read
                consume(flag)
              }
            }
          }
        val foundState = declare(literal(false))
        visit(flag => foundState := foundState.read || flag)
        val found = declare(foundState.read).read
        val totalState = declare(p._1(lane).read)
        visit { flag =>
          val mapped = declare(choose(flag)(literal(2.0))(literal(1.0))).read
          totalState := totalState.read / literal(2.0) - mapped
        }
        val total = declare(totalState.read).read
        p._2(lane) := choose(found)(total)(p._1(lane).read)
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("seven parameter tuples exactly match explicit DSL IR effects and CUDA artifacts"):
    val actual = ScalaKernels.tupleScale
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): Expr[T] = local(names.dequeue(), initial).read
    val reference = CudaDsl.kernel(actual.name, paramsTuple((input[Float]("data"), output[Float]("target"),
        value[Int]("count"), value[Float]("factor"), value[Float]("bias"),
        value[Boolean]("enabled"), value[Double]("cutoff")))) { p =>
      val count = declare(p._3)
      val factor = declare(p._4)
      val bias = declare(p._5)
      val enabled = declare(p._6)
      val cutoff = declare(p._7)
      scoped {
        val i = declare(blockIdx.x * blockDim.x + threadIdx.x)
        when(i < count && enabled && cutoff > literal(0.0)) {
          p._2(i) := p._1(i).read * factor + bias
        }
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)
    assertEquals(actual.params, reference.params)
    assertEquals(actual.signature.abiDescriptors, reference.signature.abiDescriptors)

  test("tuple row fields guards and ordered scalar folds exactly match primitive explicit IR"):
    val actual = ScalaKernels.tupleRows
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"),
        value[Int]("rows"), value[Int]("columns"), value[Float]("threshold"), value[Float]("initial"))) { p =>
      val row = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(row < p._3) {
        val start = declare(literal(-1)).read
        val end = declare(p._4 + literal(1)).read
        val state = declare(p._6)
        gpuFor(names.dequeue(), start, end) { column =>
          when(column >= literal(0)) {
            when(column < p._4) {
              val index = declare(column).read
              val item = declare(p._1(row * p._4 + column).read).read
              val even = declare(column % literal(2) === literal(0)).read
              when(even && item > p._5) {
                val scaled = declare(item * literal(2.0f)).read
                val copiedIndex = declare(index).read
                state := state.read - scaled - choose(copiedIndex === literal(0))(literal(0.5f))(literal(0.0f))
              }
            }
          }
        }
        val result = declare(state.read).read
        p._2(row) := result
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("tuple reuse snapshots every field before terminal stores and recaptures only mapping values"):
    assertTupleReuse(ScalaKernels.tupleReuse)

  test("named tuple reuse has identical primitive snapshot and store semantics"):
    assertTupleReuse(ScalaKernels.namedReuse)

  private def assertTupleReuse(actual: Kernel[(DeviceBuffer[Int], DeviceBuffer[Int], Int, Int, Int)]): Unit =
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(inOut[Int]("data"), output[Int]("target"),
        value[Int]("count"), value[Int]("from"), value[Int]("until"))) { p =>
      val lane = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(lane < p._3) {
        val begin = declare(p._4)
        val end = declare(p._5)
        val total = declare(literal(0))
        val start = declare(begin.read).read
        val limit = declare(end.read).read
        begin := literal(0)
        end := literal(0)
        gpuFor(names.dequeue(), start, limit) { i =>
          val first = declare(p._1(lane).read + i).read
          val saved = declare(p._1(lane).read).read
          val index = declare(i).read
          when(first >= literal(0)) {
            p._1(lane) := first + literal(1)
            total := total.read + (saved + saved + index)
          }
        }
        val state = declare(total.read)
        gpuFor(names.dequeue(), start, limit) { i =>
          val first = declare(p._1(lane).read + i).read
          val saved = declare(p._1(lane).read).read
          val index = declare(i).read
          when(first >= literal(0)) { state := state.read - first - saved }
        }
        val result = declare(state.read).read
        p._2(lane) := result
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("tuple flatMap keeps outer snapshots inner bounds identity fields and one scalar state"):
    val actual = ScalaKernels.tupleNested
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Double]("data"), output[Double]("target"),
        value[Int]("count"), value[Int]("rounds"), value[Boolean]("enabled"))) { p =>
      val lane = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(lane < p._3) {
        val fixedStart = declare(literal(0)).read
        val fixedEnd = declare(literal(2)).read
        val start = declare(literal(0)).read
        val end = declare(p._4).read
        val state = declare(p._1(lane).read)
        gpuFor(names.dequeue(), start, end) { outer =>
          val index = declare(outer).read
          val original = declare(p._1(lane).read).read
          val enabled = declare(p._5).read
          val innerStart = declare(literal(0)).read
          val innerEnd = declare(index).read
          gpuFor(names.dequeue(), innerStart, innerEnd) { inner =>
            when(inner % literal(2) === literal(0)) {
              val item = declare(original / literal(2.0)).read
              val flag = declare(enabled).read
              val combined = declare(inner + index).read
              when(flag && combined > literal(0)) {
                val copiedItem = declare(item).read
                val copiedFlag = declare(flag).read
                val copiedIndex = declare(combined).read
                gpuFor(names.dequeue(), fixedStart, fixedEnd) { k =>
                  val value = declare(choose(k === literal(0))(copiedItem)(copiedItem + literal(1.0))).read
                  state := state.read / literal(2.0) - value
                }
              }
            }
          }
        }
        val result = declare(state.read).read
        p._2(lane) := result
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("tuple Float and Int state snapshots all next fields before stores"):
    assertTupleFoldRows(ScalaKernels.tupleFoldRows)

  test("named Float Int folds match independent primitive locals and stores"):
    assertTupleFoldRows(ScalaKernels.namedFoldRows)

  private def assertTupleFoldRows(actual: Kernel[(DeviceBuffer[Float], DeviceBuffer[Float], DeviceBuffer[Int], Int, Int, Float)]): Unit =
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Float]("data"), output[Float]("target"),
        output[Int]("visits"), value[Int]("rows"), value[Int]("columns"), value[Float]("seed"))) { p =>
      val row = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(row < p._4) {
        val start = declare(literal(-1)).read
        val end = declare(p._5 + literal(1)).read
        val total = declare(p._6)
        val visits = declare(literal(0))
        gpuFor(names.dequeue(), start, end) { column =>
          when(column >= literal(0)) {
            when(column < p._5) {
              val index = declare(column).read
              val item = declare(p._1(row * p._5 + column).read).read
              when((index % literal(2) === literal(0)) && (item !== literal(0.0f))) {
                val nextTotal = declare(total.read - item - choose(visits.read % literal(2) === literal(0))(literal(0.5f))(literal(0.0f))).read
                val nextVisits = declare(visits.read + literal(1)).read
                total := nextTotal
                visits := nextVisits
              }
            }
          }
        }
        p._2(row) := total.read
        p._3(row) := visits.read
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("tuple fold reuse keeps saved results independent of later seeds and cross field updates"):
    assertTupleFoldReuse(ScalaKernels.tupleFoldReuse)

  test("named fold reuse preserves previous fields and independent seeds"):
    assertTupleFoldReuse(ScalaKernels.namedFoldReuse)

  private def assertTupleFoldReuse(actual: Kernel[(DeviceBuffer[Int], DeviceBuffer[Int], Int, Int, Int)]): Unit =
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(inOut[Int]("data"), output[Int]("target"),
        value[Int]("count"), value[Int]("from"), value[Int]("until"))) { p =>
      val lane = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(lane < p._3) {
        val begin = declare(p._4)
        val end = declare(p._5)
        val start = declare(begin.read).read
        val limit = declare(end.read).read
        begin := literal(0)
        end := literal(0)
        val first = declare(p._1(lane).read)
        val second = declare(p._1(lane).read + literal(1))
        gpuFor(names.dequeue(), start, limit) { i =>
          when(i % literal(2) === literal(0)) {
            val item = declare(p._1(lane).read + i).read
            val nextFirst = declare(second.read).read
            val nextSecond = declare(first.read - item).read
            first := nextFirst
            second := nextSecond
          }
        }
        p._1(lane) := first.read
        val laterFirst = declare(first.read)
        val laterSecond = declare(second.read)
        gpuFor(names.dequeue(), start, limit) { i =>
          when(i % literal(2) === literal(0)) {
            val item = declare(p._1(lane).read + i).read
            val nextFirst = declare(laterSecond.read + item).read
            val nextSecond = declare(laterFirst.read).read
            laterFirst := nextFirst
            laterSecond := nextSecond
          }
        }
        p._1(lane) := first.read + laterSecond.read
        p._2(lane) := second.read + laterFirst.read
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("nested tuple folds refresh Double Boolean seeds and share state across inner traversals"):
    assertTupleFoldNested(ScalaKernels.tupleFoldNested)

  test("nested named folds preserve Double Boolean state across flattening"):
    assertTupleFoldNested(ScalaKernels.namedFoldNested)

  private def assertTupleFoldNested(actual: Kernel[(DeviceBuffer[Double], DeviceBuffer[Double], Int, Int, Boolean)]): Unit =
    val names = namesOf(actual)
    def declare[T](initial: Expr[T])(using CudaType[T], BlockBuilder): LocalVariable[T] = local(names.dequeue(), initial)
    val reference = CudaDsl.kernel(actual.name, params(input[Double]("data"), output[Double]("target"),
        value[Int]("count"), value[Int]("rounds"), value[Boolean]("enabled"))) { p =>
      val lane = declare(blockIdx.x * blockDim.x + threadIdx.x).read
      when(lane < p._3) {
        val total = declare(p._1(lane).read)
        val roundsStart = declare(literal(0)).read
        val roundsEnd = declare(p._4).read
        gpuFor(names.dequeue(), roundsStart, roundsEnd) { round =>
          val start = declare(literal(0)).read
          val end = declare(round).read
          val state = declare(total.read)
          val flag = declare(literal(false))
          gpuFor(names.dequeue(), start, end) { i =>
            val index = declare(i).read
            val item = declare(p._1(lane).read).read
            val enabled = declare(p._5).read
            val innerStart = declare(literal(0)).read
            val innerEnd = declare(index).read
            gpuFor(names.dequeue(), innerStart, innerEnd) { j =>
              val copiedIndex = declare(j).read
              val copiedItem = declare(item).read
              val copiedEnabled = declare(enabled).read
              when(copiedEnabled) {
                val nextState = declare(choose(flag.read)(state.read / literal(2.0) - copiedItem)(state.read - copiedItem)).read
                val nextFlag = declare((state.read > literal(0.0)) !== flag.read).read
                state := nextState
                flag := nextFlag
              }
            }
          }
          total := state.read + choose(flag.read)(literal(0.25))(literal(0.5))
        }
        p._2(lane) := total.read
      }
    }
    assert(names.isEmpty)
    assertReference(actual, reference)

  test("all fixtures preserve source maps scope unique names validation and deterministic CUDA"):
    val factories: Vector[() => Kernel[?]] = Vector(() => ScalaKernels.scale, () => ScalaKernels.branches,
      () => ScalaKernels.shortCircuit, () => ScalaKernels.doubles, () => ScalaKernels.rowSum,
      () => ScalaKernels.rangeBounds, () => ScalaKernels.nestedRanges, () => ScalaKernels.guardedRows,
      () => ScalaKernels.guardedState, () => ScalaKernels.nestedGuards, () => ScalaKernels.yieldRows,
      () => ScalaKernels.yieldReuse, () => ScalaKernels.yieldNested, () => ScalaKernels.foldRows,
      () => ScalaKernels.foldReuse, () => ScalaKernels.foldNested, () => ScalaKernels.flatMapRows,
      () => ScalaKernels.flatMapReuse, () => ScalaKernels.flatMapNested, () => ScalaKernels.tupleScale,
      () => ScalaKernels.tupleRows, () => ScalaKernels.tupleReuse, () => ScalaKernels.tupleNested,
      () => ScalaKernels.tupleFoldRows, () => ScalaKernels.tupleFoldReuse, () => ScalaKernels.tupleFoldNested,
      () => ScalaKernels.namedFoldRows, () => ScalaKernels.namedFoldReuse, () => ScalaKernels.namedFoldNested,
      () => ScalaKernels.namedReuse, () => ScalaKernels.sharedExchange,
      () => ScalaKernels.sharedReuse, () => ScalaKernels.sharedFlags,
      () => ScalaKernels.phaseExchange, () => ScalaKernels.phaseReuse,
      () => ScalaKernels.warpExchange, () => ScalaKernels.warpReuse, () => ScalaKernels.warpGroups,
      () => ScalaKernels.warpSum, () => ScalaKernels.warpGroupSums, () => ScalaKernels.warpSumRounds,
      () => ScalaKernels.blockSum, () => ScalaKernels.blockTreeMax, () => ScalaKernels.blockSumReuse,
      () => ScalaKernels.shuffleRotate, () => ScalaKernels.shufflePrefix, () => ScalaKernels.shuffleFold,
      () => ScalaKernels.atomicHistogram, () => ScalaKernels.atomicCompact, () => ScalaKernels.atomicSharedSum,
      () => ScalaKernels.scopedFlag, () => ScalaKernels.scopedExchange, () => ScalaKernels.scopedSharedCounter,
      () => ScalaKernels.scopedBounds, () => ScalaKernels.scopedBitmask, () => ScalaKernels.scopedClaim,
      () => ScalaKernels.mathActivation, () => ScalaKernels.mathLogistic, () => ScalaKernels.mathDistance,
      () => ScalaKernels.bitPack, () => ScalaKernels.negateBlend, () => ScalaKernels.convertBlend,
      () => ScalaKernels.localWindow, () => ScalaKernels.scaleHalf, () => ScalaKernels.scaleBrain,
      () => ScalaKernels.mixedTanh, () => ScalaKernels.halfTile, () => ScalaKernels.brainDynamic,
      () => ScalaKernels.halfWindow, () => ScalaKernels.stagedPlanes)
    factories.foreach { factory =>
      val actual = factory()
      val statements = all(actual.body)
      val locals = statements.collect { case d: LocalDeclaration[?] => d.local }
      assertEquals(locals.map(_.name).distinct.size, locals.size)
      val indices = statements.collect { case loop: ForLoop => loop.index.name }
      assertEquals((locals.map(_.name) ++ indices).distinct.size, locals.size + indices.size)
      assert(KernelValidator.validate(actual).isValid)
      val generated = CudaCodegen.generate(actual).toOption.get
      val mapped = generated.sourceMap.entries.map(_.sourceSpan)
      val shared = actual.sharedMemory
      val bindings = locals.map(_.name) ++ indices ++ shared.map(_.name)
      assertEquals(bindings.distinct.size, bindings.size)
      shared.foreach { declaration =>
        assertNotEquals(declaration.span, SourceSpan.Unknown)
        assert(declaration.span.file.replace('\\', '/').endsWith("examples/ScalaKernels.scala"))
        assert(mapped.contains(declaration.span), s"unmapped shared declaration: $declaration")
      }
      statements.foreach { statement =>
        assertNotEquals(statement.span, SourceSpan.Unknown)
        assert(statement.span.file.replace('\\', '/').endsWith("examples/ScalaKernels.scala"))
        assert(mapped.contains(statement.span), s"unmapped statement: $statement")
      }
      val second = factory()
      assertNotEquals(locals.head.name, all(second.body).collectFirst { case d: LocalDeclaration[?] => d.local.name }.get)
      assertEquals(generated.cudaSource, CudaCodegen.generate(second).toOption.get.cudaSource)
    }
