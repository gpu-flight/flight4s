package flight4s.runtime.cuda

import flight4s.runtime.cuda.internal.{CudaDriverBackend, InFlightLease, InFlightResourceState}

/** Row-major GEMM dimensions: A is m x k, B is k x n, C is m x n. */
final case class GemmShape(m: Int, n: Int, k: Int):
  require(m > 0 && n > 0 && k > 0, s"GEMM dimensions must be positive: $m x $n x $k")

/** One cuBLASLt handle; GEMMs run with full FP32 compute, never TF32. */
final class CudaBlas private[cuda] (
    val context: CudaContext,
    backend: CudaDriverBackend,
    handle: Long
) extends CudaInFlightResource:
  private val lifetime = InFlightResourceState[CudaDriverFailure] { () =>
    val status = backend.destroyBlasHandle(context.nativeHandle, handle)
    if status.succeeded then
      context.unregister(contextResource)
      Right(())
    else Left(CudaDriverFailure.fromStatus("cuBLASLt handle destruction", status))
  }

  private[cuda] val contextResource: AutoCloseable = () => closeFromContext()

  def isOpen: Boolean = context.synchronizedLifecycle(lifetime.isOpen && context.isOpen)

  def gemmF32(
      a: CudaDeviceBuffer[Float],
      b: CudaDeviceBuffer[Float],
      c: CudaDeviceBuffer[Float],
      shape: GemmShape,
      alpha: Float = 1.0f,
      beta: Float = 0.0f,
      workspace: Option[CudaDeviceBuffer[Float]] = None,
      stream: Option[CudaStream] = None
  ): Either[CudaDriverFailure, Unit] =
    require(a != null && b != null && c != null, "GEMM buffers must not be null")
    require(shape != null, "GEMM shape must not be null")
    require(workspace != null && stream != null, "GEMM optional arguments must not be null")
    require(a.context eq context, "GEMM matrix A must belong to the same CUDA context")
    require(b.context eq context, "GEMM matrix B must belong to the same CUDA context")
    require(c.context eq context, "GEMM matrix C must belong to the same CUDA context")
    workspace.foreach { ws =>
      require(ws != null, "GEMM workspace buffer must not be null")
      require(ws.context eq context, "GEMM workspace must belong to the same CUDA context")
      require(!(ws eq a) && !(ws eq b) && !(ws eq c), "GEMM workspace must not alias A, B, or C")
    }
    stream.foreach { s =>
      require(s != null, "GEMM stream must not be null")
      require(s.context eq context, "GEMM stream must belong to the same CUDA context")
    }
    require(!(c eq a) && !(c eq b), "GEMM output buffer C must not alias input buffer A or B")
    context.synchronizedLifecycle {
      requireOpen()
      val expectedA = shape.m.toLong * shape.k.toLong
      val expectedB = shape.k.toLong * shape.n.toLong
      val expectedC = shape.m.toLong * shape.n.toLong
      require(
        a.elementCount.toLong == expectedA,
        s"A must hold ${shape.m} x ${shape.k} elements, found ${a.elementCount}"
      )
      require(
        b.elementCount.toLong == expectedB,
        s"B must hold ${shape.k} x ${shape.n} elements, found ${b.elementCount}"
      )
      require(
        c.elementCount.toLong == expectedC,
        s"C must hold ${shape.m} x ${shape.n} elements, found ${c.elementCount}"
      )
      a.requireOpen()
      b.requireOpen()
      c.requireOpen()
      workspace.foreach(_.requireOpen())
      stream.foreach(_.requireOpen())
      val tracked: Vector[CudaInFlightResource] =
        Vector(this, a, b, c) ++ workspace
      def submit(streamHandle: Long) =
        backend.executeGemmF32(
          contextHandle = context.nativeHandle,
          blasHandle = handle,
          streamHandle = streamHandle,
          m = shape.m,
          n = shape.n,
          k = shape.k,
          alpha = alpha,
          beta = beta,
          aAddress = a.nativeAddress,
          bAddress = b.nativeAddress,
          cAddress = c.nativeAddress,
          workspaceAddress = workspace.map(_.nativeAddress).getOrElse(0L),
          workspaceBytes = workspace.map(_.sizeBytes).getOrElse(0L)
        )
      val status = stream match
        case Some(value) => value.submitTracked(tracked)(submit)
        case None => context.submitDefaultTracked(tracked)(submit(0L))
      if status.succeeded then Right(())
      else Left(CudaDriverFailure.fromStatus("cuBLASLt GEMM", status))
    }

  def close(): Either[CudaDriverFailure, Unit] = context.synchronizedLifecycle {
    if lifetime.isReleased then Right(())
    else
      context.requireOpen()
      lifetime.requestClose()
  }

  private def closeFromContext(): Unit = context.synchronizedLifecycle {
    if !lifetime.isReleased then
      lifetime.requestClose() match
        case Left(failure) => throw CudaDriverException(failure)
        case Right(()) => ()
  }

  override private[cuda] def acquireInFlight(): InFlightLease[CudaDriverFailure] =
    requireOpen()
    lifetime.acquire()

  override private[cuda] def acquireRetained(): InFlightLease[CudaDriverFailure] =
    requireOpen()
    lifetime.acquireRetained()

  override private[cuda] def acquireWhileRetained(): InFlightLease[CudaDriverFailure] =
    lifetime.acquireWhileRetained()

  private def requireOpen(): Unit =
    context.requireOpen()
    if !lifetime.isOpen then throw IllegalStateException("cuBLASLt handle is closed")
