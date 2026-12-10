package flight4s.runtime.cuda

import java.nio.file.Path

import munit.FunSuite

import flight4s.core.codegen.{CompilerOptions, CudaCodegen, GeneratedCudaModule}
import flight4s.core.compiler.*
import flight4s.core.dsl.CudaDsl.*
import flight4s.core.ir.Kernel
import flight4s.core.types.{BFloat16, Float16, Float4}

class ToolkitIncludesSuite extends FunSuite:
  private val propertyDirectory = Path.of("property-headers")
  private val toolkitRoot = Path.of("toolkit-root")
  private val toolkitDirectory = toolkitRoot.resolve("include")

  private def moduleOf[Args <: Tuple](
      definition: Kernel[Args],
      options: CompilerOptions = CompilerOptions()
  ): GeneratedCudaModule =
    val generated = CudaCodegen.generate(definition, options).fold(error => fail(error.message), identity)
    GeneratedCudaModule(generated.cudaSource, generated.sourceMap, generated.compilerOptions, Vector(generated))

  private def plainModule(options: CompilerOptions = CompilerOptions()): GeneratedCudaModule =
    moduleOf(kernel("plainCopy", params(input[Float]("source"), output[Float]("out"))) { p =>
      p._2(threadIdx.x) := p._1(threadIdx.x).read
    }, options)

  private def halfModule(options: CompilerOptions = CompilerOptions()): GeneratedCudaModule =
    moduleOf(kernel("halfWiden", params(input[Float16]("source"), output[Float]("out"))) { p =>
      p._2(threadIdx.x) := convert.f16ToF32(p._1(threadIdx.x).read)
    }, options)

  private def mixedModule(): GeneratedCudaModule =
    moduleOf(kernel("mixedWiden", params(input[BFloat16]("w"), input[Float16]("a"), output[Float]("out"))) { p =>
      p._3(threadIdx.x) := convert.bf16ToF32(p._1(threadIdx.x).read) * convert.f16ToF32(p._2(threadIdx.x).read)
    })

  private def resolve(
      module: GeneratedCudaModule,
      property: Option[String],
      cudaPath: Option[String],
      files: Set[Path]
  ): Either[String, GeneratedCudaModule] =
    ToolkitIncludes.resolve(
      module,
      systemProperty = key => if key == "flight4s.cuda.include.path" then property else None,
      environment = key => if key == "CUDA_PATH" then cudaPath else None,
      isFile = files.contains
    )

  private def unreachable[A](lookup: String): String => A = key => fail(s"unexpected $lookup lookup of $key")

  test("modules without toolkit headers are returned unchanged without any lookup"):
    val module = plainModule()
    val resolved = ToolkitIncludes.resolve(module, unreachable("property"), unreachable("environment"),
      path => fail(s"unexpected file check of $path"))
    assert(resolved.toOption.get eq module)

  test("toolkit headers are detected from generated include lines"):
    assertEquals(ToolkitIncludes.requiredHeaders(plainModule().cudaSource), Vector.empty)
    assertEquals(ToolkitIncludes.requiredHeaders(halfModule().cudaSource), Vector("cuda_fp16.h"))
    assertEquals(ToolkitIncludes.requiredHeaders(mixedModule().cudaSource), Vector("cuda_bf16.h", "cuda_fp16.h"))

  test("vector kernels resolve the toolkit directory for vector_types.h"):
    val module = moduleOf(kernel("vectorCopy", params(input[Float4]("source"), output[Float4]("out"))) { p =>
      p._2(threadIdx.x) := p._1(threadIdx.x).read
    })
    assertEquals(ToolkitIncludes.requiredHeaders(module.cudaSource), Vector("vector_types.h"))
    val resolved = resolve(module, None, Some(toolkitRoot.toString), Set(toolkitDirectory.resolve("vector_types.h")))
      .fold(message => fail(message), identity)
    assertEquals(resolved.compilerOptions.additionalNvrtcOptions, Vector(s"--include-path=$toolkitDirectory"))
    assert(resolved.kernels.head eq module.kernels.head)

  test("an explicit include option wins over every lookup"):
    for option <- Vector("--include-path=C:/explicit/include", "-IC:/explicit/include") do
      val module = halfModule(CompilerOptions(additionalNvrtcOptions = Vector(option)))
      val resolved = ToolkitIncludes.resolve(module, unreachable("property"), unreachable("environment"),
        path => fail(s"unexpected file check of $path"))
      assert(resolved.toOption.get eq module, option)

  test("the system property beats CUDA_PATH"):
    val module = halfModule(CompilerOptions(additionalNvrtcOptions = Vector("--use_fast_math")))
    val files = Set(propertyDirectory.resolve("cuda_fp16.h"), toolkitDirectory.resolve("cuda_fp16.h"))
    val resolved = resolve(module, Some(propertyDirectory.toString), Some(toolkitRoot.toString), files)
      .fold(message => fail(message), identity)
    assertEquals(resolved.compilerOptions.additionalNvrtcOptions,
      Vector("--use_fast_math", s"--include-path=$propertyDirectory"))
    assertEquals(resolved.compilerOptions.languageStandard, module.compilerOptions.languageStandard)
    assertEquals(resolved.cudaSource, module.cudaSource)
    assertEquals(resolved.sourceMap, module.sourceMap)
    assert(resolved.kernels.head eq module.kernels.head)
    assert(resolved.kernels.head.signature eq module.kernels.head.signature)

  test("CUDA_PATH include directory is used when the property is absent"):
    val module = halfModule()
    val resolved = resolve(module, None, Some(toolkitRoot.toString), Set(toolkitDirectory.resolve("cuda_fp16.h")))
      .fold(message => fail(message), identity)
    assertEquals(resolved.compilerOptions.additionalNvrtcOptions, Vector(s"--include-path=$toolkitDirectory"))
    assert(resolved.kernels.head eq module.kernels.head)

  test("a directory missing one of the needed headers is skipped"):
    val module = mixedModule()
    val files = Set(
      propertyDirectory.resolve("cuda_fp16.h"),
      toolkitDirectory.resolve("cuda_fp16.h"),
      toolkitDirectory.resolve("cuda_bf16.h")
    )
    val resolved = resolve(module, Some(propertyDirectory.toString), Some(toolkitRoot.toString), files)
      .fold(message => fail(message), identity)
    assertEquals(resolved.compilerOptions.additionalNvrtcOptions, Vector(s"--include-path=$toolkitDirectory"))

  test("an unresolvable header gives an actionable message"):
    val module = mixedModule()
    val searched = resolve(module, Some(propertyDirectory.toString), Some(toolkitRoot.toString),
      Set(propertyDirectory.resolve("cuda_fp16.h")))
    val message = searched.swap.toOption.getOrElse(fail("expected the resolution to fail"))
    for expected <- Vector("cuda_bf16.h", "cuda_fp16.h", "flight4s.cuda.include.path", "CUDA_PATH",
        propertyDirectory.toString, toolkitDirectory.toString, "--include-path") do
      assert(message.contains(expected), s"missing '$expected' in: $message")

    val unset = resolve(module, None, None, Set.empty).swap.toOption.getOrElse(fail("expected the resolution to fail"))
    for expected <- Vector("cuda_bf16.h", "cuda_fp16.h", "flight4s.cuda.include.path", "CUDA_PATH") do
      assert(unset.contains(expected), s"missing '$expected' in: $unset")

  test("resolution failures surface as compile failures with the original options"):
    val module = halfModule(CompilerOptions(additionalNvrtcOptions = Vector("--use_fast_math")))
    val target = ComputeCapability(8, 9)
    val failure = ToolkitIncludes.compileFailure(module, target, "half.cu", "header missing")
    assertEquals(failure.resultCode, -1)
    assertEquals(failure.resultName, "FLIGHT4S_TOOLKIT_HEADER_NOT_FOUND")
    assertEquals(failure.compileLog, "header missing")
    assertEquals(failure.nvrtcVersion, NvrtcVersion(0, 0))
    assertEquals(failure.target, target)
    assertEquals(failure.programName, "half.cu")
    assertEquals(failure.compilerOptions, NvrtcCompileOptions.resolve(module.compilerOptions, target))
    failure.input match
      case generated: NvrtcCompilationInput.Generated => assert(generated.module eq module)
      case _: NvrtcCompilationInput.Raw[?] => fail("expected a DSL-generated input")
