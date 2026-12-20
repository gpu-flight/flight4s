package flight4s.frontend

import munit.FunSuite
import flight4s.core.codegen.{CudaCodegen, DynamicSharedMemoryRequirement}
import flight4s.core.ir.*
import flight4s.core.types.{BF16, BFloat16, F16, Float16}

class ScalaKernelLowPrecisionCompilerSuite extends FunSuite:
  private val defaultParameters = "input[Float16](\"w\"), input[BFloat16](\"v\"), output[Float16](\"out16\"), " +
    "output[BFloat16](\"outB\"), output[Float](\"outF\"), value[Int](\"count\")"
  private val flow = "straight into f16ToF32 or bf16ToF32"

  private def factory(body: String, schema: String, parameters: String): String = s"""
    package quotedlowprecisionfixture
    import scala.annotation.experimental
    import flight4s.frontend.ScalaKernel.*
    import flight4s.core.types.{BFloat16, Float16}
    import flight4s.core.ir.MemoryOrder
    $schema
    class Definitions:
      @experimental
      def definition = kernel("lowPrecision", params($parameters)) { p =>
        $body
      }
  """

  private def accepted(body: String, schema: String = "", parameters: String = defaultParameters)(
      check: Kernel[Tuple] => Unit): Unit =
    CompilerHarness.withDirectory { directory =>
      val result = CompilerHarness.compile(directory, "LowPrecision", factory(body, schema, parameters))
      assertEquals(result.errors, Vector.empty)
      CompilerHarness.withClasses(Seq(result.classes)) { loader =>
        val definition = loader.loadClass("quotedlowprecisionfixture.Definitions")
        val staged = definition.getMethod("definition").invoke(definition.getConstructor().newInstance()).asInstanceOf[Kernel[Tuple]]
        assert(KernelValidator.validate(staged).isValid, KernelValidator.validate(staged).errors)
        check(staged)
      }
    }

  private def cuda(kernel: Kernel[?]): String = CudaCodegen.generate(kernel).toOption.get.cudaSource

  private def contains(source: String, markers: String*): Unit =
    markers.foreach(marker => assert(source.contains(marker), s"missing $marker in\n$source"))

  private def matches(source: String, pattern: String): Unit =
    assert(pattern.r.findFirstIn(source).isDefined, s"missing /$pattern/ in\n$source")

  test("F16 and BF16 buffers widen element reads and narrow straight into element writes"):
    accepted("""
      val i = blockIdx.x * blockDim.x + threadIdx.x
      if i < p._6 then
        val x = f16ToF32(p._1(i))
        val y = bf16ToF32(p._2(i))
        p._3(i) = f32ToF16(x * 1.5f)
        p._4(i) = f32ToBF16(y + x)
        p._5(i) = f16ToF32((p._1(i): Float16)) + bf16ToF32(p._2(i))
    """) { kernel =>
      val source = cuda(kernel)
      contains(source, "#include <cuda_fp16.h>", "#include <cuda_bf16.h>", "const __half* w", "const __nv_bfloat16* v",
        "__half* out16", "__nv_bfloat16* outB", "__half2float(", "__float2half_rn(", "__bfloat162float(",
        "__float2bfloat16_rn(")
    }

  test("inOut buffers and immutable buffer aliases read and write through the markers"):
    accepted("""
      val cells = p._1
      val alias = cells
      val i = blockIdx.x * blockDim.x + threadIdx.x
      if i < p._3 then
        alias(i) = f32ToF16(f16ToF32(cells(i)) * 2.0f)
        p._2(i) = f32ToBF16(bf16ToF32(p._2(i)) + f16ToF32(alias(i)))
    """, parameters = "inOut[Float16](\"cells\"), inOut[BFloat16](\"brains\"), value[Int](\"count\")") { kernel =>
      val source = cuda(kernel)
      contains(source, "__half* cells", "__nv_bfloat16* brains", "__half2float(cells[", "__float2half_rn(",
        "__bfloat162float(brains[", "__float2bfloat16_rn(")
      assert(!source.contains("const __half*"), source)
    }

  test("static shared rank 1, 2 and 3 arrays store narrowed values and widen their reads"):
    accepted("""
      val tile = sharedArray[Float16](64)
      val plane = sharedArray2D[BFloat16](2, 32)
      val cube = sharedArray3D[Float16](2, 2, 16)
      val lane = threadIdx.x
      val i = blockIdx.x * blockDim.x + lane
      tile(lane) = f32ToF16(if i < p._6 then f16ToF32(p._1(i)) else 0.0f)
      plane(lane / 32, lane % 32) = f32ToBF16(f16ToF32(tile(lane)) * 0.5f)
      cube(lane / 32, (lane / 16) % 2, lane % 16) = f32ToF16(bf16ToF32(plane(lane / 32, lane % 32)))
      barrier()
      if i < p._6 then p._3(i) = f32ToF16(f16ToF32(cube((lane / 32 + 1) % 2, (lane / 16) % 2, lane % 16)) + 1.0f)
    """) { kernel =>
      assertEquals(kernel.sharedMemory.map(_.valueType), Vector(F16, BF16, F16))
      val source = cuda(kernel)
      matches(source, """__shared__ __half \w+\[64\];""")
      matches(source, """__shared__ __nv_bfloat16 \w+\[2\]\[32\];""")
      matches(source, """__shared__ __half \w+\[2\]\[2\]\[16\];""")
      contains(source, "__half2float(", "__float2half_rn(", "__bfloat162float(", "__float2bfloat16_rn(")
    }

  test("dynamic shared arrays admit both formats and record a two-byte launch requirement"):
    accepted("""
      val tile = dynamicSharedArray[BFloat16]()
      val alias = tile
      val lane = threadIdx.x
      alias(lane) = f32ToBF16(bf16ToF32(p._2(lane)) * 1.5f)
      barrier()
      p._4(lane) = f32ToBF16(bf16ToF32(tile((lane + 1) % 32)))
    """) { kernel =>
      val generated = CudaCodegen.generate(kernel).toOption.get
      assertEquals(generated.launchRequirements.dynamicSharedMemory,
        Some(DynamicSharedMemoryRequirement(elementSizeBytes = 2, elementAlignmentBytes = 2)))
      matches(generated.cudaSource, """extern __shared__ __align__\(2\) __nv_bfloat16 \w+\[\];""")
    }
    accepted("""
      val tile = dynamicSharedArray[Float16]()
      tile(threadIdx.x) = f32ToF16(1.5f)
      barrier()
      p._3(threadIdx.x) = f32ToF16(f16ToF32(tile(0)) + 1.0f)
    """) { kernel =>
      matches(cuda(kernel), """extern __shared__ __align__\(2\) __half \w+\[\];""")
    }

  test("local arrays hold 16-bit elements per thread with static and dynamic indices"):
    accepted("""
      val window = localArray[Float16](2)
      val brains = localArray[BFloat16](2)
      val alias = window
      val i = blockIdx.x * blockDim.x + threadIdx.x
      if i < p._6 then
        window(0) = f32ToF16(f16ToF32(p._1(i)))
        alias(1) = f32ToF16(f16ToF32(window(0)) * 2.0f)
        brains(i % 2) = f32ToBF16(f16ToF32(alias(i % 2)))
        p._4(i) = f32ToBF16(bf16ToF32(brains(i % 2)) + 1.0f)
    """) { kernel =>
      val source = cuda(kernel)
      matches(source, """__half \w+\[2\];""")
      matches(source, """__nv_bfloat16 \w+\[2\];""")
      assert(!source.contains("__shared__"), source)
    }

  test("imported, qualified and renamed markers share one lowering"):
    accepted("""
      val i = blockIdx.x * blockDim.x + threadIdx.x
      if i < p._6 then
        p._3(i) = flight4s.frontend.ScalaKernel.f32ToF16(widen(p._1(i)) * 1.5f)
        p._4(i) = narrowBrain(ScalaKernel.bf16ToF32(p._2(i)))
        p._5(i) = ScalaKernel.f16ToF32(p._1(i)) + bf16ToF32(p._2(i))
    """, schema = "import flight4s.frontend.ScalaKernel\nimport flight4s.frontend.ScalaKernel.{f16ToF32 as widen, f32ToBF16 as narrowBrain}") { kernel =>
      contains(cuda(kernel), "__half2float(", "__float2half_rn(", "__bfloat162float(", "__float2bfloat16_rn(")
    }

  test("each marker stages a Convert node whose span is the marker call"):
    val body = """
      val i = threadIdx.x
      val x = f16ToF32(p._1(i))
      val y = bf16ToF32(p._2(i))
      p._3(i) = f32ToF16(x)
      p._4(i) = f32ToBF16(y)
    """
    val lines = factory(body, "", defaultParameters).split("\n", -1)
    accepted(body) { kernel =>
      val located = kernel.body.statements.collect {
        case LocalDeclaration(_, conversion: Convert[?, ?], statement) => (conversion.span, statement)
        case Store(_, conversion: Convert[?, ?], statement) => (conversion.span, statement)
      }.map { (span, statement) =>
        assertEquals(span.file, statement.file)
        assertEquals(span.startLine, span.endLine)
        lines(span.startLine - 1).substring(span.startColumn - 1, span.endColumn - 1)
      }
      assertEquals(located, Vector("f16ToF32(p._1(i))", "bf16ToF32(p._2(i))", "f32ToF16(x)", "f32ToBF16(y)"))
    }

  private def rejected(body: String, message: String, schema: String = "", parameters: String = defaultParameters): Unit =
    CompilerHarness.withDirectory { directory =>
      val result = CompilerHarness.compile(directory, "RejectedLowPrecision", factory(body, schema, parameters))
      assert(result.errors.exists(_.contains(message)), result.errors.mkString("\n"))
      assert(!result.errors.exists(_.contains("Exception occurred while executing macro expansion")), result.errors.mkString("\n"))
    }

  test("16-bit locals, copies and narrowings outside an element write reject with the flow diagnostic"):
    rejected("val h = p._1(0); p._5(0) = 1.0f", flow)
    rejected("var h = p._2(0); p._5(0) = 1.0f", flow)
    rejected("p._3(0) = p._1(0)", flow)
    rejected("p._3(0) = if p._6 > 0 then f32ToF16(1.0f) else f32ToF16(2.0f)", flow)
    rejected("val h = f32ToF16(1.5f); p._5(0) = 1.0f", flow)
    rejected("val pair = (1, p._1(0)); p._5(0) = 1.0f", flow)

  test("widening accepts only a direct element read, never a round trip or another 16-bit expression"):
    rejected("p._5(0) = f16ToF32(f32ToF16(1.5f))", flow)
    rejected("p._5(0) = f16ToF32(if p._6 > 0 then p._1(0) else p._1(1))", flow)
    rejected("p._5(0) = f16ToF32(Float16.fromFloat(1.5f))", flow)
    rejected("p._5(0) = f16ToF32(warpShuffle(-1, p._1(0), 0))", flow)
    rejected("p._5(0) = f16ToF32(exp(p._1(0)))", flow)

  test("16-bit comparisons and host conversion helpers reject with the flow diagnostic"):
    rejected("if p._1(0) == p._1(1) then p._5(0) = 1.0f", flow)
    rejected("p._5(0) = if p._2(0) != p._2(1) then 1.0f else 0.0f", flow)
    rejected("p._5(0) = if p._1(0).equals(p._1(1)) then 1.0f else 0.0f", flow)
    rejected("val y = p._1(0).toFloat; p._5(0) = y", flow)
    rejected("p._5(0) = p._2(0).toFloat", flow)
    rejected("val b = p._1(0).toShortBits; p._5(0) = 1.0f", flow)
    rejected("val b = p._2(0).bits; p._5(0) = 1.0f", flow)
    rejected("p._3(0) = Float16.fromFloat(1.5f)", flow)
    rejected("p._4(0) = BFloat16.fromFloat(1.5f)", flow)
    rejected("val h = BFloat16.fromFloat(1.0f); p._5(0) = 1.0f", flow)

  test("16-bit bit accessors used as primitive operands reject with the flow diagnostic"):
    rejected("p._5(0) = 1.0f + p._2(0).bits", flow)
    rejected("val k = p._6 + p._1(0).toShortBits; p._5(0) = 1.0f", flow)
    rejected("if 1.0f == p._2(0).bits then p._5(0) = 1.0f", flow)
    rejected("p._5(0) = 1.0f + (p._1(0).bits + 1)", flow)

  test("scala.Any members on a 16-bit receiver reject with the flow diagnostic"):
    rejected("val h = p._1(0).##; p._5(0) = 1.0f", flow)
    rejected("p._5(0) = if p._2(0).isInstanceOf[BFloat16] then 1.0f else 0.0f", flow)

  test("same-named host helpers are never lowered as conversion markers"):
    val schema = "object Host { def f16ToF32(value: Float16): Float = value.toFloat; " +
      "def f32ToF16(value: Float): Float16 = Float16.fromFloat(value) }; " +
      "import Host.{f16ToF32 as hostWiden, f32ToF16 as hostNarrow}"
    rejected("p._5(0) = Host.f16ToF32(p._1(0))", flow, schema)
    rejected("p._3(0) = Host.f32ToF16(1.5f)", flow, schema)
    rejected("p._5(0) = hostWiden(p._1(0))", flow, schema)
    rejected("p._3(0) = hostNarrow(1.5f)", flow, schema)

  test("scalar 16-bit parameters, traversals, tuple fields and fold states reject with the flow diagnostic"):
    rejected("p._2(0) = 1.0f", flow, parameters = "value[Float16](\"h\"), output[Float](\"outF\")")
    rejected("p._2(0) = 1.0f", flow, parameters = "value[BFloat16](\"h\"), output[Float](\"outF\")")
    rejected("val m = deviceRange(0, p._6).map(i => p._1(i)); p._5(0) = 1.0f", flow)
    rejected("val m = deviceRange(0, p._6).map(i => (i, p._2(i))); p._5(0) = 1.0f", flow)
    rejected("val s = deviceRange(0, p._6).foldLeft(p._1(0))((state, k) => state); p._5(0) = 1.0f", flow)

  test("atomic statements and block reduction declarations keep their own 16-bit rejections"):
    val cells = "inOut[Float16](\"cells\"), output[Float](\"outF\"), value[Int](\"count\")"
    rejected("atomic(p._1(0)).add(f32ToF16(1.0f))", "atomics support Int and Float elements only", parameters = cells)
    rejected("atomicBlock(p._1(0)).store(f32ToF16(1.0f), MemoryOrder.Relaxed)",
      "scoped atomics support Int, Float and Double elements only", parameters = cells)
    rejected("atomicDevice(p._1(0)).store(f32ToF16(1.0f), MemoryOrder.Release)",
      "scoped atomics support Int, Float and Double elements only", parameters = cells)
    rejected("val scratch = blockReduction[Float16](64); p._5(0) = 1.0f", "block reductions support Int, Float and Double elements only")

  test("atomic results, shuffles, warp reductions and device math on 16-bit elements report the flow diagnostic"):
    val cells = "inOut[Float16](\"cells\"), output[Float](\"outF\"), value[Int](\"count\")"
    rejected("val old = atomicDevice(p._1(0)).load(MemoryOrder.Relaxed); p._2(0) = 1.0f", flow, parameters = cells)
    rejected("val s = warpShuffle(-1, p._1(0), 0); p._5(0) = 1.0f", flow)
    rejected("val s = warpShuffleXor(-1, p._2(0), 1); p._5(0) = 1.0f", flow)
    rejected("val s = warpReduceSum(-1, p._1(0)); p._5(0) = 1.0f", flow)
    rejected("val s = warpReduceTree(-1, p._2(0))((a, b) => a); p._5(0) = 1.0f", flow)
    rejected("val e = exp(p._1(0)); p._5(0) = 1.0f", flow)
    rejected("p._3(0) = warpShuffle(-1, p._1(0), 0)", flow)
    rejected("p._4(0) = warpReduceSum(-1, p._2(0))", flow)
    rejected("p._3(0) = exp(p._1(0))", flow)

  test("16-bit arithmetic, ordering and negation stay Scala typer errors"):
    rejected("p._5(0) = f16ToF32(p._1(0) + p._1(1))", "is not a member of flight4s.core.types.Float16")
    rejected("p._3(0) = p._1(0) * 2.0f", "is not a member of flight4s.core.types.Float16")
    rejected("if p._2(0) < p._2(1) then p._5(0) = 1.0f", "is not a member of flight4s.core.types.BFloat16")
    rejected("p._3(0) = -p._1(0)", "is not a member of flight4s.core.types.Float16")
    rejected("p._5(0) = f32ToF16(1.5f)", "Required: Float")

  test("other low-precision, unsigned and vector types stay rejected as storage"):
    val storage = "Int, Float, Double, Boolean, Float16 and BFloat16 elements only"
    rejected("val tile = sharedArray[flight4s.core.types.Float8E4M3](4)", storage)
    rejected("val tile = sharedArray2D[flight4s.core.types.UInt](2, 4)", storage)
    rejected("val tile = dynamicSharedArray[flight4s.core.types.Float2]()", storage)
    rejected("val window = localArray[flight4s.core.types.Float8E5M2](2)", storage)
    rejected("()", "buffer parameters only", parameters = "input[flight4s.core.types.Float8E4M3](\"x\")")
    rejected("()", "buffer parameters only", parameters = "output[flight4s.core.types.UInt](\"x\")")

  test("host calls fail on the conversion markers"):
    intercept[IllegalStateException](ScalaKernel.f16ToF32(Float16.fromFloat(1.0f)))
    intercept[IllegalStateException](ScalaKernel.f32ToF16(1.0f))
    intercept[IllegalStateException](ScalaKernel.bf16ToF32(BFloat16.fromFloat(1.0f)))
    intercept[IllegalStateException](ScalaKernel.f32ToBF16(1.0f))

  test("16-bit conversions work with write ascriptions, type aliases, loops, traversals, and collectives"):
    accepted("""
      val scratch = blockReduction[Float](64)
      val i = blockIdx.x * blockDim.x + threadIdx.x
      val values = deviceRange(0, p._6).map(k => f16ToF32(p._1(k)) + bf16ToF32(p._2(k)))
      val folded = values.foldLeft(0.0f)((acc, x) => acc + x)
      val reduced = scratch.sum(folded)
      for k <- 0 until p._6 do
        p._3(k) = (f32ToF16(reduced): Half)
        p._4(k) = (f32ToBF16(reduced): BF)
    """, schema = "type Half = Float16; type BF = BFloat16",
      parameters = "input[Half](\"w\"), input[BF](\"v\"), output[Half](\"out16\"), output[BF](\"outB\"), output[Float](\"outF\"), value[Int](\"count\")") { kernel =>
      val source = cuda(kernel)
      contains(source, "__half2float(", "__bfloat162float(", "__float2half_rn(", "__float2bfloat16_rn(")
    }

  test("symmetric Any operations and named-tuple 16-bit fields reject with the flow diagnostic"):
    rejected("p._5(0) = if 1.0f.equals(p._1(0)) then 1.0f else 0.0f", flow)
    rejected("p._5(0) = if (1.0f: Any) == p._1(0) then 1.0f else 0.0f", flow)
    rejected("val m = deviceRange(0, p._6).map(i => (idx = i, v = p._1(i))); p._5(0) = 1.0f", flow)
    rejected("val s = deviceRange(0, p._6).foldLeft((0.0f, p._1(0)))((st, _) => st); p._5(0) = 1.0f", flow)

  test("macro hardening: dynamic shared atomics, effectful receivers, Nothing assignment, singleton types, and tuple aliases"):
    // Atomics on dynamic shared arrays are supported.
    accepted("""
      val dyn = dynamicSharedArray[Int]()
      val lane = threadIdx.x
      dyn(lane) = 0
      barrier()
      atomic(dyn(0)).add(1)
      val prev = atomicBlock(dyn(0)).fetchAdd(1, MemoryOrder.Relaxed)
      p._1(lane) = prev
    """, parameters = "output[Int](\"out\")") { kernel =>
      val source = cuda(kernel)
      contains(source, "extern __shared__", "::atomicAdd(", "::__nv_atomic_fetch_add(")
    }

    // Singleton tuple field types widen cleanly in traversals.
    accepted("""
      val pairs = deviceRange(0, p._2).map(i => (1: 1, i))
      val total = pairs.foldLeft(0)((acc, pair) => acc + pair._1 + pair._2)
      p._1(0) = total
    """, parameters = "output[Int](\"out\"), value[Int](\"n\")") { _ => () }

    // Effectful receivers must not be silently dropped.
    rejected("var t = 0; val i = { t = 99; threadIdx }.x; p._5(0) = i.toFloat", "does not translate")
    rejected("var t = 0; val r = { t = 99; flight4s.frontend.ScalaKernel }.deviceRange(0, p._6); r.foreach(i => p._5(i) = 0.0f)", "originate from deviceRange")
    rejected("var t = 0; val pairs = deviceRange(0, p._6).map(i => ({ t = 99; Tuple2 }).apply(i, i)); p._5(0) = 0.0f", "tuple values require")

    // Assigning Nothing to a device var produces a clean diagnostic, not an ExprCastException.
    rejected("var x = 0; x = ???", "does not translate")

    // Singleton literal types cannot be used as invariant storage element types.
    rejected("val tile = sharedArray[1](4)", "Int, Float, Double, Boolean, Float16 and BFloat16 elements only")
    rejected("val scratch = blockReduction[1](32)", "block reductions support Int, Float and Double elements only")

    // Widened tuple aliases must be rejected.
    rejected("val r = deviceRange(0, p._6).foldLeft((0, 1))((s, i) => (s._2, s._1 + i)); val x: Any = r; p._5(0) = 0.0f", "primitive locals and immutable buffer aliases only")
