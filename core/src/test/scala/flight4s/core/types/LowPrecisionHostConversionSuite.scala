package flight4s.core.types

import munit.FunSuite

class LowPrecisionHostConversionSuite extends FunSuite:
  private def f16(value: Float): Int = Float16.fromFloat(value).toShortBits & 0xffff
  private def bf16(value: Float): Int = BFloat16.fromFloat(value).toShortBits & 0xffff

  test("Float16 narrows exact values signed zeros and infinities"):
    assertEquals(f16(1.0f), 0x3c00)
    assertEquals(f16(-2.0f), 0xc000)
    assertEquals(f16(0.5f), 0x3800)
    assertEquals(f16(0.0f), 0x0000)
    assertEquals(f16(-0.0f), 0x8000)
    assertEquals(f16(Float.PositiveInfinity), 0x7c00)
    assertEquals(f16(Float.NegativeInfinity), 0xfc00)
    assertEquals(f16(65504.0f), 0x7bff)

  test("Float16 rounds ties to even through normals subnormals and overflow"):
    val ulp = math.scalb(1.0f, -10)
    assertEquals(f16(1.0f + ulp / 2), 0x3c00)
    assertEquals(f16(1.0f + ulp * 1.5f), 0x3c02)
    assertEquals(f16(1.0f + ulp * 0.75f), 0x3c01)
    assertEquals(f16(math.scalb(1.0f, -24)), 0x0001)
    assertEquals(f16(math.scalb(1.0f, -25)), 0x0000)
    assertEquals(f16(math.scalb(3.0f, -25)), 0x0002)
    assertEquals(f16(65520.0f), 0x7c00)
    assertEquals(f16(65519.0f), 0x7bff)

  test("BFloat16 narrows exact values signed zeros and infinities"):
    assertEquals(bf16(1.0f), 0x3f80)
    assertEquals(bf16(-2.0f), 0xc000)
    assertEquals(bf16(0.5f), 0x3f00)
    assertEquals(bf16(0.0f), 0x0000)
    assertEquals(bf16(-0.0f), 0x8000)
    assertEquals(bf16(Float.PositiveInfinity), 0x7f80)
    assertEquals(bf16(Float.NegativeInfinity), 0xff80)

  test("BFloat16 rounds ties to even and overflows to infinity"):
    val ulp = math.scalb(1.0f, -7)
    assertEquals(bf16(1.0f + ulp / 2), 0x3f80)
    assertEquals(bf16(1.0f + ulp * 1.5f), 0x3f82)
    assertEquals(bf16(1.0f + ulp * 0.75f), 0x3f81)
    assertEquals(bf16(Float.MaxValue), 0x7f80)
    assertEquals(bf16(-Float.MaxValue), 0xff80)

  test("widening is exact and every non-NaN pattern round trips"):
    assertEquals(Float16.fromBits(0x3c00.toShort).toFloat, 1.0f)
    assertEquals(BFloat16.fromBits(0x3f80.toShort).toFloat, 1.0f)
    for bits <- 0 until 65536 do
      val half = Float16.fromBits(bits.toShort)
      if !half.toFloat.isNaN then assertEquals(f16(half.toFloat), bits, s"f16 $bits")
      val brain = BFloat16.fromBits(bits.toShort)
      if !brain.toFloat.isNaN then assertEquals(bf16(brain.toFloat), bits, s"bf16 $bits")

  test("NaN stays NaN in both formats"):
    assert(Float16.fromFloat(Float.NaN).toFloat.isNaN)
    assert(BFloat16.fromFloat(Float.NaN).toFloat.isNaN)
    assert(BFloat16.fromFloat(java.lang.Float.intBitsToFloat(0x7f800001)).toFloat.isNaN)
