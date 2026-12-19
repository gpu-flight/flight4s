package flight4s.core.ir

import munit.FunSuite

import flight4s.core.dsl.CudaDsl.*
import flight4s.core.types.*

class ValidationSuite extends FunSuite:
  test("a structurally valid kernel passes validation"):
    val source = input[Float16]("source")
    val result = output[Float]("result")
    val index = threadIdx.x
    val definition = kernel("promoteValues", params(source, result)) { bindings =>
      val boundSource = bindings.head
      val boundResult = bindings.tail.head
      when(index < literal(32)) {
        boundResult(index) := boundSource(index).read.toAccumulator
      }
    }

    assertEquals(KernelValidator.validate(definition), ValidationResult(Vector.empty))
    assertEquals(source.access, BufferAccess.ReadOnly)
    assertEquals(result.access, BufferAccess.ReadWrite)

  test("kernel and parameter names must be unique CUDA identifiers"):
    val first = input[Float]("source-value")
    val second = output[Float]("source-value")
    val definition =
      KernelIR("invalid kernel", params(first, second), Block(Vector.empty))

    val codes = KernelValidator.validate(definition).errors.map(_.code)

    assert(codes.contains(ValidationCode.InvalidKernelName))
    assertEquals(codes.count(_ == ValidationCode.InvalidParameterName), 2)
    assert(codes.contains(ValidationCode.DuplicateParameterName))

  test("buffer references must resolve to buffer parameters"):
    val scalar = value[Float]("scale")
    val unknownTarget =
      BufferElement[Float, ReadWrite]("missing", literal(0), F32)
    val scalarTarget =
      BufferElement[Float, ReadWrite]("scale", literal(0), F32)
    val definition = KernelIR(
      "invalidReferences",
      params(scalar),
      Block(
        Vector(
          Store(unknownTarget, literal(1.0f)),
          Store(scalarTarget, literal(1.0f))
        )
      )
    )

    val codes = KernelValidator.validate(definition).errors.map(_.code)

    assert(codes.contains(ValidationCode.UnknownBuffer))
    assert(codes.contains(ValidationCode.ExpectedBuffer))

  test("runtime validation catches forged buffer type and access mismatches"):
    val readOnly = input[Float]("source")
    val forgedWrite =
      BufferElement[Float, ReadWrite]("source", literal(0), F32)
    val wrongType =
      BufferElement[Int, ReadWrite]("source", literal(1), I32)
    val definition = KernelIR(
      "forgedAccess",
      params(readOnly),
      Block(
        Vector(
          Store(forgedWrite, literal(1.0f)),
          Store(wrongType, literal(1))
        )
      )
    )

    val codes = KernelValidator.validate(definition).errors.map(_.code)

    assert(codes.contains(ValidationCode.WriteToReadOnlyBuffer))
    assert(codes.contains(ValidationCode.BufferTypeMismatch))

  test("validation result exposes an Either boundary"):
    val valid =
      KernelValidator.validate(KernelIR("empty", params(), Block(Vector.empty)))
    val invalid =
      KernelValidator.validate(KernelIR("not valid", params(), Block(Vector.empty)))

    assertEquals(valid.toEither, Right(()))
    assert(invalid.toEither.isLeft)

  test("only declared CUDA intrinsics are accepted"):
    val result = output[Float]("result")
    val unknownIndex = Intrinsic("warpIdx.x", I32)
    val definition = kernel("unknownIntrinsic", params(result)) { bindings =>
      bindings.head(unknownIndex) := literal(1.0f)
    }

    val codes = KernelValidator.validate(definition).errors.map(_.code)

    assert(codes.contains(ValidationCode.UnknownIntrinsic))

  test("CUDA built-ins and double-underscore reserved identifiers are rejected"):
    for bad <- Vector("threadIdx", "blockIdx", "blockDim", "gridDim", "warpSize", "__shared__", "__syncthreads") do
      val definition = KernelIR(bad, params(value[Int](bad)), Block(Vector.empty))
      val codes = KernelValidator.validate(definition).errors.map(_.code)
      assert(codes.contains(ValidationCode.InvalidKernelName), bad)
      assert(codes.contains(ValidationCode.InvalidParameterName), bad)

  test("direct IR rejects invalid binary and comparison operand types"):
    val badRemainder = KernelIR(
      "badRem", params(output[Float]("out")),
      Block(Vector(Store(BufferElement[Float, ReadWrite]("out", literal(0), F32),
        Binary(BinaryOperator.Remainder, literal(1.0f), literal(2.0f), F32))))
    )
    assert(KernelValidator.validate(badRemainder).errors.exists(_.code == ValidationCode.ExpressionTypeMismatch))

    val badBoolOrder = KernelIR(
      "badBoolOrder", params(output[Boolean]("out")),
      Block(Vector(Store(BufferElement[Boolean, ReadWrite]("out", literal(0), Bool),
        Compare(ComparisonOperator.LessThan, literal(true), literal(false), Bool))))
    )
    assert(KernelValidator.validate(badBoolOrder).errors.exists(_.code == ValidationCode.ExpressionTypeMismatch))

    val fp8 = Literal(Float8E4M3.fromBits(0.toByte), FP8E4M3)
    val badFp8Add = KernelIR(
      "badFp8Add", params(output[Float8E4M3]("out")),
      Block(Vector(Store(BufferElement[Float8E4M3, ReadWrite]("out", literal(0), FP8E4M3),
        Binary(BinaryOperator.Add, fp8, fp8, FP8E4M3))))
    )
    assert(KernelValidator.validate(badFp8Add).errors.exists(_.code == ValidationCode.ExpressionTypeMismatch))

  test("module validation rejects incompatible explicit dynamic shared arrays across kernels"):
    val k1 = kernel("first", params(output[Float]("out"))) { p =>
      val s = dynamicSharedArray[Float]("sharedBuf")
      p._1(threadIdx.x) := s(threadIdx.x).read
    }
    val k2 = kernel("second", params(output[Double]("out"))) { p =>
      val s = dynamicSharedArray[Double]("sharedBuf")
      p._1(threadIdx.x) := s(threadIdx.x).read
    }
    val validation = ModuleValidator.validate(module(kernels = Vector(k1, k2)))
    assert(validation.errors.exists(_.code == ValidationCode.ModuleSymbolConflict))
