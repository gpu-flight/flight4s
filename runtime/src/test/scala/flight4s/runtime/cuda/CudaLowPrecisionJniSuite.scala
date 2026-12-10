package flight4s.runtime.cuda

import scala.reflect.ClassTag

import munit.FunSuite
import flight4s.core.codegen.{CudaCodegen, GeneratedCudaModule}
import flight4s.core.compiler.{NvrtcArtifact, NvrtcCompilationError, NvrtcCompileFailure}
import flight4s.core.dsl.CudaDsl.*
import flight4s.core.ir.Kernel
import flight4s.core.launch.{Block as LaunchBlock, Grid, LaunchConfig}
import flight4s.core.types.{BFloat16, CudaType, Float16}

class CudaLowPrecisionJniSuite extends FunSuite:
  private val counts = Vector(0, 1, 63, 64, 65, 193, 257)
  private val scales = Vector(1.5f, -0.1f)
  private val tail = 32
  private val sentinel = 0x5a5a

  private val scaleHalf = kernel("scaleHalf", params(input[Float16]("w"), output[Float16]("out"),
      value[Float]("scale"), value[Int]("n"))) { p =>
    val i = let("i", blockIdx.x * blockDim.x + threadIdx.x)
    when(i < p._4) {
      val x = let("x", convert.f16ToF32(p._1(i).read))
      p._2(i) := convert.f32ToF16(x * p._3)
    }
  }

  private val scaleBrain = kernel("scaleBrain", params(input[BFloat16]("w"), output[BFloat16]("out"),
      value[Float]("scale"), value[Int]("n"))) { p =>
    val i = let("i", blockIdx.x * blockDim.x + threadIdx.x)
    when(i < p._4) {
      val x = let("x", convert.bf16ToF32(p._1(i).read))
      p._2(i) := convert.f32ToBF16(x * p._3)
    }
  }

  private val mixedTanh = kernel("mixedTanh", params(input[BFloat16]("w"), input[Float16]("a"),
      output[Float16]("out"), value[Int]("n"))) { p =>
    val i = let("i", blockIdx.x * blockDim.x + threadIdx.x)
    when(i < p._4) {
      val product = let("product", convert.bf16ToF32(p._1(i).read) * convert.f16ToF32(p._2(i).read))
      p._3(i) := convert.f32ToF16(tanh(product))
    }
  }

  private def withContext(body: CudaContext => Unit): Unit =
    assume(sys.props.contains("flight4s.cuda.native.path"), "set flight4s.cuda.native.path to run JNI tests")
    val context = CudaContext.open(0) match
      case Right(context) => context
      case Left(failure) if failure.resultName == "CUDA_ERROR_NO_DEVICE" =>
        assume(false, "CUDA device is not available")
        throw AssertionError("unreachable")
      case Left(failure) => fail(failure.message)
    try body(context)
    finally context.close()

  private def withFunction[Args <: Tuple](
      context: CudaContext,
      definition: Kernel[Args],
      compile: GeneratedCudaModule => Either[NvrtcCompilationError, NvrtcArtifact]
  )(body: CudaFunction[Args] => Unit): Unit =
    val generated = CudaCodegen.generate(definition).fold(error => fail(error.message), identity)
    val module = GeneratedCudaModule(generated.cudaSource, generated.sourceMap, generated.compilerOptions, Vector(generated))
    assertEquals(module.compilerOptions.additionalNvrtcOptions, Vector.empty)
    val artifact = compile(module) match
      case Right(artifact) => artifact
      case Left(failure: NvrtcCompileFailure) => fail(failure.message + "\n" + failure.compileLog)
      case Left(failure) => fail(failure.message)
    assert(artifact.compilerOptions.values.exists(_.startsWith("--include-path=")), artifact.compilerOptions.values)
    val loaded = context.load(artifact).fold(failure => fail(failure.message), identity)
    try body(loaded.function(generated).fold(failure => fail(failure.message), identity))
    finally loaded.close()

  private def direct(context: CudaContext, programName: String)(module: GeneratedCudaModule) =
    NvrtcCompiler.compile(module, context.computeCapability, programName)

  private def config(count: Int): LaunchConfig =
    LaunchConfig(Grid.x(Integer.max(1, (count + 127) / 128)), LaunchBlock.x(128))

  private def hex(bits: Short): String = f"0x${bits & 0xffff}%04x"

  // Specials first, then seeded non-NaN bit patterns.
  private def patterns[H: ClassTag](
      specials: Vector[H],
      fromBits: Short => H,
      isNaN: H => Boolean,
      seed: Long
  ): Int => Array[H] = count =>
    val random = scala.util.Random(seed)
    val generated = Iterator.continually(fromBits(random.nextInt(65536).toShort)).filterNot(isNaN)
    (specials.iterator ++ generated).take(count).toArray

  private def checkScaleContract[H: ClassTag](
      context: CudaContext,
      data: Int => Array[H],
      toBits: H => Short,
      fromBits: Short => H,
      reference: (H, Float) => Short,
      launch: (CudaDeviceBuffer[H], CudaDeviceBuffer[H], Float, Int, LaunchConfig) => Either[CudaLaunchFailure, Unit]
  )(using CudaType[H], CudaHostCodec[H]): Unit =
    var checked = 0
    for count <- counts; scale <- scales do
      val values = data(Integer.max(count, 1))
      val source = context.allocate[H](values.length).fold(failure => fail(failure.message), identity)
      val out = context.allocate[H](count + tail).fold(failure => fail(failure.message), identity)
      try
        assertEquals(source.copyFrom(values), Right(()))
        assertEquals(out.copyFrom(Array.fill(count + tail)(fromBits(sentinel.toShort))), Right(()))
        assertEquals(launch(source, out, scale, count, config(count)), Right(()))
        assertEquals(context.synchronize(), Right(()))
        val produced = out.copyToArray().fold(failure => fail(failure.message), identity).map(h => hex(toBits(h))).toVector
        val expected = values.take(count).map(h => hex(reference(h, scale))).toVector
        assertEquals(produced.take(count), expected, s"count=$count scale=$scale")
        assertEquals(produced.drop(count), Vector.fill(tail)(hex(sentinel.toShort)), s"count=$count scale=$scale")
        val preserved = source.copyToArray().fold(failure => fail(failure.message), identity).map(h => hex(toBits(h)))
        assertEquals(preserved.toVector, values.map(h => hex(toBits(h))).toVector, s"count=$count scale=$scale")
        checked += count
      finally
        out.close()
        source.close()
    assertEquals(checked, counts.sum * scales.size)

  private val halfData = patterns[Float16](
    Vector(0x0000, 0x8000, 0x0001, 0x8001, 0x0003, 0x03ff, 0x83ff, 0x0400, 0x3c00, 0xbc00, 0x3555,
      0x7bff, 0xfbff, 0x7c00, 0xfc00).map(bits => Float16.fromBits(bits.toShort)) ++
      Vector(60000f, -50000f, 44000f, 0.1f, -3.14159f).map(Float16.fromFloat),
    Float16.fromBits, _.toFloat.isNaN, 16L
  )

  private val brainData = patterns[BFloat16](
    Vector(0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x0080, 0x3f80, 0xbf80, 0x3eab, 0x7f7f, 0xff7f,
      0x7f40, 0x7f00, 0x7f80, 0xff80).map(bits => BFloat16.fromBits(bits.toShort)) ++
      Vector(60000f, -50000f, 1e-30f, 0.1f, -3.14159f).map(BFloat16.fromFloat),
    BFloat16.fromBits, _.toFloat.isNaN, 18L
  )

  test("F16 load, Float compute and F16 store match the host bit for bit"):
    withContext { context =>
      withFunction(context, scaleHalf, direct(context, "low_precision_f16.cu")) { function =>
        checkScaleContract[Float16](context, halfData, _.toShortBits, Float16.fromBits,
          (w, scale) => Float16.fromFloat(w.toFloat * scale).toShortBits,
          (w, out, scale, n, launchConfig) => function.launch(scaleHalf.bind((w, out, scale, n)), launchConfig))
      }
    }

  test("BF16 load, Float compute and BF16 store match the host bit for bit"):
    withContext { context =>
      withFunction(context, scaleBrain, direct(context, "low_precision_bf16.cu")) { function =>
        checkScaleContract[BFloat16](context, brainData, _.toShortBits, BFloat16.fromBits,
          (w, scale) => BFloat16.fromFloat(w.toFloat * scale).toShortBits,
          (w, out, scale, n, launchConfig) => function.launch(scaleBrain.bind((w, out, scale, n)), launchConfig))
      }
    }

  test("NaN inputs produce NaN outputs in both formats"):
    withContext { context =>
      val halfNaNs = Vector(0x7e00, 0xfe00, 0x7c01, 0x7fff).map(bits => Float16.fromBits(bits.toShort))
      withFunction(context, scaleHalf, direct(context, "low_precision_f16_nan.cu")) { function =>
        val source = context.allocate[Float16](halfNaNs.size).toOption.get
        val out = context.allocate[Float16](halfNaNs.size).toOption.get
        try
          assertEquals(source.copyFrom(halfNaNs.toArray), Right(()))
          assertEquals(function.launch(scaleHalf.bind((source, out, 1.5f, halfNaNs.size)), config(halfNaNs.size)), Right(()))
          assertEquals(context.synchronize(), Right(()))
          val produced = out.copyToArray().toOption.get.toVector
          assert(produced.forall(_.toFloat.isNaN), produced.map(h => hex(h.toShortBits)))
        finally
          out.close()
          source.close()
      }
      val brainNaNs = Vector(0x7fc0, 0xffc0, 0x7f81, 0x7fff).map(bits => BFloat16.fromBits(bits.toShort))
      withFunction(context, scaleBrain, direct(context, "low_precision_bf16_nan.cu")) { function =>
        val source = context.allocate[BFloat16](brainNaNs.size).toOption.get
        val out = context.allocate[BFloat16](brainNaNs.size).toOption.get
        try
          assertEquals(source.copyFrom(brainNaNs.toArray), Right(()))
          assertEquals(function.launch(scaleBrain.bind((source, out, 1.5f, brainNaNs.size)), config(brainNaNs.size)), Right(()))
          assertEquals(context.synchronize(), Right(()))
          val produced = out.copyToArray().toOption.get.toVector
          assert(produced.forall(_.toFloat.isNaN), produced.map(h => hex(h.toShortBits)))
        finally
          out.close()
          source.close()
      }
    }

  test("BF16 weights times F16 activations through tanh store F16 within half an ulp"):
    withContext { context =>
      val cache = NvrtcCompilationCache(4)
      val compile = (module: GeneratedCudaModule) =>
        cache.compile(module, context.computeCapability, "low_precision_mixed.cu")
      withFunction(context, mixedTanh, compile) { function =>
        val random = scala.util.Random(29L)
        val weightSpecials = Vector(0.0f, -0.0f, 1.0f, -1.0f, 100.0f, 1e-3f)
        val activationSpecials = Vector(0.5f, 2.0f, -0.0f, 0.25f, -3.0f, 1000.0f)
        for count <- counts do
          val size = Integer.max(count, 1)
          val weights = (weightSpecials.iterator ++ Iterator.continually(random.nextFloat() * 6 - 3))
            .take(size).map(BFloat16.fromFloat).toArray
          val activations = (activationSpecials.iterator ++ Iterator.continually(random.nextFloat() * 4 - 2))
            .take(size).map(Float16.fromFloat).toArray
          val w = context.allocate[BFloat16](size).toOption.get
          val a = context.allocate[Float16](size).toOption.get
          val out = context.allocate[Float16](count + tail).toOption.get
          try
            assertEquals(w.copyFrom(weights), Right(()))
            assertEquals(a.copyFrom(activations), Right(()))
            assertEquals(out.copyFrom(Array.fill(count + tail)(Float16.fromBits(sentinel.toShort))), Right(()))
            assertEquals(function.launch(mixedTanh.bind((w, a, out, count)), config(count)), Right(()))
            assertEquals(context.synchronize(), Right(()))
            val produced = out.copyToArray().toOption.get
            for i <- 0 until count do
              val expected = scala.math.tanh((weights(i).toFloat * activations(i).toFloat).toDouble)
              val actual = produced(i).toFloat
              assert(scala.math.abs(actual - expected) <= 6e-4,
                s"count=$count i=$i w=${weights(i).toFloat} a=${activations(i).toFloat} actual=$actual expected=$expected")
            assertEquals(produced.drop(count).map(h => hex(h.toShortBits)).toVector,
              Vector.fill(tail)(hex(sentinel.toShort)), s"count=$count")
            assertEquals(w.copyToArray().toOption.get.map(_.toShortBits).toVector, weights.map(_.toShortBits).toVector)
            assertEquals(a.copyToArray().toOption.get.map(_.toShortBits).toVector, activations.map(_.toShortBits).toVector)
          finally
            out.close()
            a.close()
            w.close()
      }
    }
