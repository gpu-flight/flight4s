package flight4s.runtime.cuda

import java.nio.{ByteBuffer, ByteOrder}
import flight4s.core.types.CudaType
import flight4s.runtime.cuda.internal.CudaDriverBackend

/** Pool limits: cached (idle) bytes per pool, and the largest pooled request. */
final case class MemoryPoolConfig(
    maxCachedBytes: Long = 256L * 1024 * 1024,
    maxBlockBytes: Long = 64L * 1024 * 1024
):
  require(maxCachedBytes >= 0L, "maxCachedBytes must not be negative")
  require(maxBlockBytes >= 256L, "maxBlockBytes must be at least 256 bytes")

final case class PoolStatistics(
    hits: Long,
    misses: Long,
    passThroughs: Long,
    cachedBytes: Long,
    liveBytes: Long,
    failedReleases: Long
)

object CudaMemoryPool:
  private val MaxPooledPinnedBytes = 1L << 30

  /** Loan-pattern pool: trims and closes on every exit path. */
  def scoped[A](context: CudaContext, config: MemoryPoolConfig = MemoryPoolConfig())(
      body: CudaMemoryPool => Either[CudaDriverFailure, A]
  ): Either[CudaDriverFailure, A] =
    context.createPool(config).flatMap { pool =>
      val result =
        try body(pool)
        catch
          case error: Throwable =>
            try
              pool.close().left.foreach { failure =>
                error.addSuppressed(CudaDriverException(failure))
              }
            catch
              case closeError: Throwable =>
                error.addSuppressed(closeError)
            throw error
      result match
        case Left(failure) =>
          try pool.close()
          catch case _: Throwable => ()
          Left(failure)
        case Right(value) => pool.close().map(_ => value)
    }

/** Caches freed device and pinned blocks per power-of-two size class. Pooled
  * buffers keep their ordinary types and lease semantics; only close() changes
  * meaning, returning the block to the pool instead of freeing it. */
final class CudaMemoryPool private[cuda] (
    context: CudaContext,
    backend: CudaDriverBackend,
    config: MemoryPoolConfig
):
  private final class DeviceBlock(val handle: Long, val classBytes: Long):
    var wrapper: AutoCloseable = null
    var freed: Boolean = false

  private final class PinnedBlock(val handle: Long, val classBytes: Long, val storage: ByteBuffer):
    var wrapper: AutoCloseable = null
    var freed: Boolean = false

  private var deviceCached = Vector.empty[DeviceBlock]
  private var pinnedCached = Vector.empty[PinnedBlock]
  private var liveDevice = Vector.empty[DeviceBlock]
  private var livePinned = Vector.empty[PinnedBlock]
  private var draining = false
  private var closed = false
  private var hits = 0L
  private var misses = 0L
  private var passThroughs = 0L
  private var failedReleases = 0L
  private var cachedBytesCount = 0L
  private var liveBytesCount = 0L

  private[cuda] val contextResource: AutoCloseable = () => closeFromContext()

  def statistics: PoolStatistics = context.synchronizedLifecycle {
    PoolStatistics(hits, misses, passThroughs, cachedBytesCount, liveBytesCount, failedReleases)
  }

  def allocate[T](elementCount: Int)(using
      valueType: CudaType[T]
  ): Either[CudaDriverFailure, CudaDeviceBuffer[T]] =
    context.synchronizedLifecycle {
      requireOpenPool()
      require(
        elementCount > 0,
        s"pooled device buffer element count must be positive: $elementCount"
      )
      val sizeBytes = Math.multiplyExact(elementCount.toLong, valueType.sizeBytes.toLong)
      if sizeBytes > config.maxBlockBytes then
        context.allocate[T](elementCount).map { buffer =>
          passThroughs += 1
          buffer
        }
      else
        val classBytes = roundUp(sizeBytes)
        takeDevice(classBytes).map(Right(_)).getOrElse {
          val result = backend.allocateDeviceMemory(context.nativeHandle, classBytes)
          if result.status.succeeded then
            require(result.handle != 0L, "successful CUDA device allocation returned a null address")
            misses += 1
            Right(new DeviceBlock(result.handle, classBytes))
          else
            Left(CudaDriverFailure.fromStatus(s"CUDA pooled device allocation of $classBytes bytes", result.status))
        }.map { block =>
          liveDevice :+= block
          liveBytesCount += block.classBytes
          val buffer = new CudaDeviceBuffer[T](
            context = context,
            valueType = valueType,
            elementCount = elementCount,
            sizeBytes = sizeBytes,
            handle = block.handle,
            backend = backend,
            releaseOverride = Some(() => returnDevice(block))
          )
          block.wrapper = buffer
          buffer
        }
    }

  def allocatePinned[T](elementCount: Int)(using
      valueType: CudaType[T]
  ): Either[CudaDriverFailure, CudaPinnedBuffer[T]] =
    context.synchronizedLifecycle {
      requireOpenPool()
      require(
        elementCount > 0,
        s"pooled pinned buffer element count must be positive: $elementCount"
      )
      val sizeBytes = Math.multiplyExact(elementCount.toLong, valueType.sizeBytes.toLong)
      require(
        sizeBytes <= Int.MaxValue,
        s"CUDA pinned buffers require at most ${Int.MaxValue} bytes: $sizeBytes"
      )
      if sizeBytes > config.maxBlockBytes || sizeBytes > CudaMemoryPool.MaxPooledPinnedBytes then
        context.allocatePinned[T](elementCount).map { buffer =>
          passThroughs += 1
          buffer
        }
      else
        val classBytes = roundUp(sizeBytes)
        takePinned(classBytes).map(Right(_)).getOrElse {
          val result = backend.allocatePinnedMemory(context.nativeHandle, classBytes)
          if result.status.succeeded then
            try
              require(result.handle != 0L, "successful CUDA pinned allocation returned a null address")
              require(
                result.storage != null && result.storage.isDirect &&
                  result.storage.capacity() == classBytes.toInt,
                "successful CUDA pinned allocation returned invalid storage"
              )
            catch
              case error: Throwable =>
                if result.handle != 0L then
                  backend.freePinnedMemory(context.nativeHandle, result.handle)
                throw error
            misses += 1
            Right(new PinnedBlock(result.handle, classBytes, result.storage))
          else
            Left(CudaDriverFailure.fromStatus(s"CUDA pooled pinned allocation of $classBytes bytes", result.status))
        }.map { block =>
          livePinned :+= block
          liveBytesCount += block.classBytes
          val buffer = new CudaPinnedBuffer[T](
            context = context,
            valueType = valueType,
            elementCount = elementCount,
            sizeBytes = sizeBytes,
            handle = block.handle,
            storage = block.storage.slice(0, Math.toIntExact(sizeBytes)).order(ByteOrder.nativeOrder()),
            backend = backend,
            releaseOverride = Some(() => returnPinned(block))
          )
          block.wrapper = buffer
          buffer
        }
    }

  def withBuffer[T, A](elementCount: Int)(
      body: CudaDeviceBuffer[T] => Either[CudaDriverFailure, A]
  )(using CudaType[T]): Either[CudaDriverFailure, A] =
    allocate[T](elementCount).flatMap(loan(_)(body))

  def withPinned[T, A](elementCount: Int)(
      body: CudaPinnedBuffer[T] => Either[CudaDriverFailure, A]
  )(using CudaType[T]): Either[CudaDriverFailure, A] =
    allocatePinned[T](elementCount).flatMap(loan(_)(body))

  def trim(): Either[CudaDriverFailure, Unit] = context.synchronizedLifecycle {
    requireOpenPool()
    trimLocked()
  }

  def close(): Either[CudaDriverFailure, Unit] = context.synchronizedLifecycle {
    if closed then Right(())
    else if liveDevice.nonEmpty || livePinned.nonEmpty then
      Left(
        CudaDriverFailure(
          operation = "CUDA memory pool close",
          resultCode = -1,
          resultName = "FLIGHT4S_POOL_LIVE_BUFFERS",
          resultDescription =
            s"the pool still owns ${liveDevice.size + livePinned.size} live buffers",
          infoLog = "",
          errorLog = ""
        )
      )
    else
      trimLocked().map { _ =>
        closed = true
        context.unregister(contextResource)
      }
  }

  // Failures keep the body's result precedence documented in the design note.
  private def loan[R <: AutoCloseable, A](resource: R)(
      body: R => Either[CudaDriverFailure, A]
  ): Either[CudaDriverFailure, A] =
    val result =
      try body(resource)
      catch
        case error: Throwable =>
          closeRecording(resource, Some(error))
          throw error
    result match
      case left @ Left(_) =>
        closeRecording(resource, None)
        left
      case Right(value) =>
        try
          resource.close()
          Right(value)
        catch case error: CudaDriverException => Left(error.failure)

  private def closeRecording(resource: AutoCloseable, primaryError: Option[Throwable]): Unit =
    try resource.close()
    catch
      case _: CudaDriverException =>
        context.synchronizedLifecycle { failedReleases += 1 }
      case closeError: Throwable =>
        primaryError.foreach(_.addSuppressed(closeError))

  private def requireOpenPool(): Unit =
    context.requireOpen()
    if closed || draining then throw IllegalStateException("CUDA memory pool is closed")

  private def roundUp(bytes: Long): Long =
    var classBytes = 256L
    while classBytes < bytes do classBytes <<= 1
    classBytes

  private def takeDevice(classBytes: Long): Option[DeviceBlock] =
    val index = deviceCached.indexWhere(_.classBytes == classBytes)
    if index < 0 then None
    else
      val block = deviceCached(index)
      deviceCached = deviceCached.patch(index, Nil, 1)
      cachedBytesCount -= classBytes
      hits += 1
      Some(block)

  private def takePinned(classBytes: Long): Option[PinnedBlock] =
    val index = pinnedCached.indexWhere(_.classBytes == classBytes)
    if index < 0 then None
    else
      val block = pinnedCached(index)
      pinnedCached = pinnedCached.patch(index, Nil, 1)
      cachedBytesCount -= classBytes
      hits += 1
      Some(block)

  private def returnDevice(block: DeviceBlock): Either[CudaDriverFailure, Unit] =
    context.synchronizedLifecycle {
      if block.freed then Right(())
      else if closed || draining then
        val status = backend.freeDeviceMemory(context.nativeHandle, block.handle)
        if status.succeeded then
          block.freed = true
          block.wrapper = null
          liveDevice = liveDevice.filterNot(_ eq block)
          liveBytesCount -= block.classBytes
          if draining && liveDevice.isEmpty && livePinned.isEmpty &&
              deviceCached.isEmpty && pinnedCached.isEmpty then
            closed = true
          Right(())
        else Left(CudaDriverFailure.fromStatus("CUDA pooled device free", status))
      else
        block.wrapper = null
        liveDevice = liveDevice.filterNot(_ eq block)
        liveBytesCount -= block.classBytes
        if cachedBytesCount + block.classBytes > config.maxCachedBytes then
          val status = backend.freeDeviceMemory(context.nativeHandle, block.handle)
          if status.succeeded then
            block.freed = true
            Right(())
          else
            // Keep the block cached for a later trim; the close itself succeeds.
            failedReleases += 1
            deviceCached :+= block
            cachedBytesCount += block.classBytes
            Right(())
        else
          deviceCached :+= block
          cachedBytesCount += block.classBytes
          Right(())
    }

  private def returnPinned(block: PinnedBlock): Either[CudaDriverFailure, Unit] =
    context.synchronizedLifecycle {
      if block.freed then Right(())
      else if closed || draining then
        val status = backend.freePinnedMemory(context.nativeHandle, block.handle)
        if status.succeeded then
          block.freed = true
          block.wrapper = null
          livePinned = livePinned.filterNot(_ eq block)
          liveBytesCount -= block.classBytes
          if draining && liveDevice.isEmpty && livePinned.isEmpty &&
              deviceCached.isEmpty && pinnedCached.isEmpty then
            closed = true
          Right(())
        else Left(CudaDriverFailure.fromStatus("CUDA pooled pinned free", status))
      else
        block.wrapper = null
        livePinned = livePinned.filterNot(_ eq block)
        liveBytesCount -= block.classBytes
        if cachedBytesCount + block.classBytes > config.maxCachedBytes then
          val status = backend.freePinnedMemory(context.nativeHandle, block.handle)
          if status.succeeded then
            block.freed = true
            Right(())
          else
            failedReleases += 1
            pinnedCached :+= block
            cachedBytesCount += block.classBytes
            Right(())
        else
          pinnedCached :+= block
          cachedBytesCount += block.classBytes
          Right(())
    }

  private def trimLocked(): Either[CudaDriverFailure, Unit] =
    var firstFailure = Option.empty[CudaDriverFailure]
    deviceCached = deviceCached.filter { block =>
      if block.freed then false
      else
        val status = backend.freeDeviceMemory(context.nativeHandle, block.handle)
        if status.succeeded then
          block.freed = true
          cachedBytesCount -= block.classBytes
          false
        else
          if firstFailure.isEmpty then
            firstFailure = Some(CudaDriverFailure.fromStatus(
              s"CUDA pooled device free of ${block.classBytes} bytes", status))
          true
    }
    pinnedCached = pinnedCached.filter { block =>
      if block.freed then false
      else
        val status = backend.freePinnedMemory(context.nativeHandle, block.handle)
        if status.succeeded then
          block.freed = true
          cachedBytesCount -= block.classBytes
          false
        else
          if firstFailure.isEmpty then
            firstFailure = Some(CudaDriverFailure.fromStatus(
              s"CUDA pooled pinned free of ${block.classBytes} bytes", status))
          true
    }
    firstFailure.toLeft(())

  private def closeFromContext(): Unit = context.synchronizedLifecycle {
    if !closed then
      draining = true
      var firstError: Throwable = null
      def recordError(error: Throwable): Unit =
        if firstError == null then firstError = error
        else firstError.addSuppressed(error)

      // Request close on live pooled wrappers: idle blocks free now; in-flight
      // blocks defer until their stream/graph completes, avoiding GPU UAF and double-free.
      val activeWrappers =
        (liveDevice.map(_.wrapper) ++ livePinned.map(_.wrapper)).filter(_ != null)
      activeWrappers.foreach { wrapper =>
        try wrapper.close()
        catch case error: Throwable => recordError(error)
      }
      trimLocked().left.foreach(failure => recordError(CudaDriverException(failure)))
      if firstError != null then throw firstError
      if liveDevice.isEmpty && livePinned.isEmpty &&
          deviceCached.isEmpty && pinnedCached.isEmpty then
        closed = true
  }
