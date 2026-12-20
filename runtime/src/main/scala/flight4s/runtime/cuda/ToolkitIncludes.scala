package flight4s.runtime.cuda

import java.nio.file.{Files, InvalidPathException, Path}

import flight4s.core.codegen.GeneratedCudaModule
import flight4s.core.compiler.*

/** Resolves the CUDA toolkit include directory for generated modules. */
private[cuda] object ToolkitIncludes:
  val PropertyName: String = "flight4s.cuda.include.path"
  val EnvironmentName: String = "CUDA_PATH"
  val AlternateEnvironmentName: String = "CUDA_HOME"
  val FailureName: String = "FLIGHT4S_TOOLKIT_HEADER_NOT_FOUND"

  private val IncludeLine = """(?m)^\s*#\s*include\s*<([^>]+)>""".r

  // Codegen emits angle-bracket includes only for toolkit headers.
  def requiredHeaders(source: String): Vector[String] =
    IncludeLine
      .findAllMatchIn(source)
      .map(_.group(1).trim)
      .toVector
      .distinct

  def resolve(
      module: GeneratedCudaModule,
      systemProperty: String => Option[String] = key => sys.props.get(key),
      environment: String => Option[String] = key => sys.env.get(key),
      isFile: Path => Boolean = path => Files.isRegularFile(path)
  ): Either[String, GeneratedCudaModule] =
    val headers = requiredHeaders(module.cudaSource)
    val options = module.compilerOptions
    if headers.isEmpty || options.additionalNvrtcOptions.exists(isIncludeOption) then Right(module)
    else
      val candidates = Vector(
        systemProperty(PropertyName).map(value => (PropertyName, directory(value))),
        environment(EnvironmentName).map(value => (EnvironmentName, directory(value, "include"))),
        environment(AlternateEnvironmentName).map(value => (AlternateEnvironmentName, directory(value, "include")))
      ).flatten
      val searched = candidates.map { (source, path) =>
        (source, path, headers.filterNot(header => path.exists(dir => resolveFile(dir, header).exists(isFile))))
      }
      searched.collectFirst { case (_, Some(dir), Vector()) => dir } match
        case Some(dir) =>
          Right(
            module.copy(compilerOptions =
              options.copy(additionalNvrtcOptions = options.additionalNvrtcOptions :+ s"--include-path=$dir")
            )
          )
        case None => Left(notFound(headers, searched))

  def compileFailure(
      module: GeneratedCudaModule,
      target: ComputeCapability,
      programName: String,
      message: String
  ): NvrtcCompileFailure =
    val input = NvrtcCompilationInput.generated(module)
    NvrtcCompiler.validateRequest(input, programName)
    NvrtcCompileFailure(
      input = input,
      resultCode = -1,
      resultName = FailureName,
      compileLog = message,
      nvrtcVersion = NvrtcVersion(0, 0),
      target = target,
      compilerOptions = NvrtcCompileOptions.resolve(module.compilerOptions, target),
      programName = programName
    )

  private def isIncludeOption(option: String): Boolean =
    option.startsWith("--include-path") || option.startsWith("-I")

  private def resolveFile(directory: Path, header: String): Option[Path] =
    try Some(directory.resolve(header))
    catch case _: InvalidPathException => None

  private def directory(first: String, more: String*): Option[Path] =
    if first.isBlank then None
    else
      try Some(Path.of(first, more*))
      catch case _: InvalidPathException => None

  private def notFound(
      headers: Vector[String],
      searched: Vector[(String, Option[Path], Vector[String])]
  ): String =
    val tried =
      if searched.isEmpty then s"nothing searched: neither $PropertyName nor $EnvironmentName is set"
      else
        searched
          .map {
            case (source, Some(dir), lacking) => s"$dir (from $source, missing ${lacking.mkString(", ")})"
            case (source, None, _) => s"$source (not a usable path)"
          }
          .mkString("searched ", "; ", "")
    s"No include directory provides the CUDA toolkit header(s) ${headers.mkString(", ")}: $tried. " +
      s"Set -D$PropertyName=<toolkit include directory> or $EnvironmentName=<toolkit root>, " +
      "or pass --include-path=<dir> in CompilerOptions.additionalNvrtcOptions."
