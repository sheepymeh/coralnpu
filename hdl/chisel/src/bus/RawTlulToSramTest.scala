package bus

import chisel3._
import chisel3.simulator.scalatest.ChiselSim
import coralnpu.Parameters
import org.scalatest.freespec.AnyFreeSpec
import scala.collection.mutable
import scala.util.Random

class RawTlulToSramHarness(p: TLULParameters, maxExtraLatency: Int, pipelined: Boolean = true)
    extends Module {
  val io = IO(new Bundle {
    val tl           = Flipped(new TLULHost2Device[NoUser, NoUser](p))
    val extraLatency = Input(UInt(4.W))
  })
  val dut = Module(new RawTlulToSram(p, 4, maxExtraLatency, pipelined))
  io.tl <> dut.io.tl
  dut.io.extraLatency.foreach(_ := io.extraLatency)

  // Registered SRAM with 1-cycle reads, full-row writes
  val mem = SyncReadMem(16, UInt(128.W))
  dut.io.sram.rvalid := RegNext(dut.io.sram.enable, false.B)
  dut.io.sram.rdata  := mem.read(dut.io.sram.addr, dut.io.sram.enable && !dut.io.sram.write)
  when(dut.io.sram.enable && dut.io.sram.write) {
    mem.write(dut.io.sram.addr, dut.io.sram.wdata)
  }
}

class RawTlulToSramTest extends AnyFreeSpec with ChiselSim {
  val p = new Parameters
  p.lsuDataBits = 128
  val tlul_p = p.toTLUL()

  case class Request(write: Boolean, row: Int, data: BigInt, source: Int)

  /** Drive seeded random traffic, return per-cycle (a.ready, d.valid, d.data) and responses */
  def run(
    dut: RawTlulToSramHarness,
    latency: Int,
    seed: Int,
    cycles: Int,
    aProb: Double,
    dProb: Double,
    fillLatency: Option[Int] = None,
    switchEvery: Int = 0
  ): (Seq[(Boolean, Boolean, BigInt)], Seq[(Int, Request, BigInt)]) = {
    val rng                      = new Random(seed)
    val trace                    = mutable.ArrayBuffer[(Boolean, Boolean, BigInt)]()
    val accepted                 = mutable.Queue[(Int, Request)]()
    val done                     = mutable.ArrayBuffer[(Int, Request, BigInt)]()
    val model                    = Array.tabulate(16)(BigInt(_))
    var pending: Option[Request] = None
    var source                   = 0
    dut.io.extraLatency.poke(fillLatency.getOrElse(latency).U)
    dut.reset.poke(true.B)
    dut.clock.step()
    dut.reset.poke(false.B)
    // Fill memory so reads compare against a known model
    var filled           = 0
    def fillStep(): Unit = {
      if (dut.io.tl.d.valid.peek().litToBoolean) filled += 1
      dut.clock.step()
    }
    for (row <- 0 until 16) {
      dut.io.tl.a.valid.poke(true.B)
      dut.io.tl.a.bits.opcode.poke(TLULOpcodesA.PutFullData.asUInt)
      dut.io.tl.a.bits.address.poke((row << 4).U)
      dut.io.tl.a.bits.data.poke(row.U)
      dut.io.tl.a.bits.mask.poke(0xffff.U)
      dut.io.tl.a.bits.size.poke(4.U)
      dut.io.tl.a.bits.source.poke(0.U)
      dut.io.tl.d.ready.poke(true.B)
      while (!dut.io.tl.a.ready.peek().litToBoolean) fillStep()
      fillStep()
    }
    dut.io.tl.a.valid.poke(false.B)
    // Switch one cycle after the last fill response, as a host writing the latency CSR could
    while (filled < 16) fillStep()
    dut.io.extraLatency.poke(latency.U)
    dut.clock.step(8)

    for (cycle <- 0 until cycles) {
      // Random latency under traffic, as a host could write the latency CSR at any time
      if (switchEvery > 0 && cycle % switchEvery == 0) dut.io.extraLatency.poke(rng.nextInt(16).U)
      if (pending.isEmpty && rng.nextDouble() < aProb) {
        source = (source + 1) % 16
        pending = Some(Request(rng.nextBoolean(), rng.nextInt(16), BigInt(128, rng), source))
      }
      val dReady = rng.nextDouble() < dProb
      dut.io.tl.a.valid.poke(pending.isDefined.B)
      pending.foreach { r =>
        dut.io.tl.a.bits.opcode.poke(
          (if (r.write) TLULOpcodesA.PutFullData else TLULOpcodesA.Get).asUInt
        )
        dut.io.tl.a.bits.address.poke((r.row << 4).U)
        dut.io.tl.a.bits.data.poke(r.data.U)
        dut.io.tl.a.bits.source.poke(r.source.U)
      }
      dut.io.tl.d.ready.poke(dReady.B)
      val aReady = dut.io.tl.a.ready.peek().litToBoolean
      val dValid = dut.io.tl.d.valid.peek().litToBoolean
      val dData  = dut.io.tl.d.bits.data.peek().litValue
      trace += ((aReady, dValid, if (dValid) dData else BigInt(0)))
      if (dValid && dReady) {
        val (start, r) = accepted.dequeue()
        assert(dut.io.tl.d.bits.source.peek().litValue == r.source, s"cycle $cycle")
        done += ((cycle - start, r, dData))
      }
      if (aReady && pending.isDefined) {
        val r = pending.get
        // Reads observe writes accepted before them
        val expected = model(r.row)
        if (r.write) model(r.row) = r.data
        accepted.enqueue((cycle, r.copy(data = if (r.write) r.data else expected)))
        pending = None
      }
      dut.clock.step()
    }
    (trace.toSeq, done.toSeq)
  }

  /** Every read response carries the data the model expected */
  def checkReads(responses: Seq[(Int, Request, BigInt)], label: String): Unit =
    responses.zipWithIndex.foreach { case ((wait, r, data), i) =>
      if (!r.write) assert(data == r.data, s"$label response $i wait $wait $r")
    }

  "zero extra latency matches the build without extra latency" in {
    var reference = Seq[(Boolean, Boolean, BigInt)]()
    simulate(new RawTlulToSramHarness(tlul_p, 0)) { dut =>
      reference = run(dut, 0, seed = 7, cycles = 2000, aProb = 0.8, dProb = 0.6)._1
    }
    for (pipelined <- Seq(true, false)) {
      simulate(new RawTlulToSramHarness(tlul_p, 15, pipelined)) { dut =>
        val delayed  = run(dut, 0, seed = 7, cycles = 2000, aProb = 0.8, dProb = 0.6)._1
        val mismatch = reference.zip(delayed).indexWhere { case (a, b) => a != b }
        assert(mismatch == -1, s"pipelined $pipelined first mismatch at cycle $mismatch")
      }
    }
  }

  "extra latency delays responses without losing throughput or data" in {
    for (latency <- Seq(1, 2, 4, 15)) {
      simulate(new RawTlulToSramHarness(tlul_p, 15)) { dut =>
        val (_, streamed) = run(dut, latency, seed = 1, cycles = 400, aProb = 1.0, dProb = 1.0)
        assert(streamed.forall(_._1 == 1 + latency), s"latency $latency")
        assert(streamed.size >= 400 - (latency + 3), s"throughput $latency ${streamed.size}")
        val (_, random) = run(dut, latency, seed = 3, cycles = 2000, aProb = 0.8, dProb = 0.5)
        checkReads(random, s"latency $latency")
        assert(random.size > 500)
      }
    }
  }

  "raising extra latency right after a response does not replay it" in {
    simulate(new RawTlulToSramHarness(tlul_p, 15)) { dut =>
      val (_, streamed) =
        run(dut, 15, seed = 5, cycles = 400, aProb = 1.0, dProb = 1.0, fillLatency = Some(0))
      assert(streamed.forall(_._1 == 16))
      assert(streamed.size >= 400 - 18, s"throughput ${streamed.size}")
    }
  }

  "serialized banks take one access at a time" in {
    for (latency <- Seq(0, 1, 4, 15)) {
      simulate(new RawTlulToSramHarness(tlul_p, 15, pipelined = false)) { dut =>
        val (_, streamed) = run(dut, latency, seed = 1, cycles = 400, aProb = 1.0, dProb = 1.0)
        assert(streamed.forall(_._1 == 1 + latency), s"latency $latency")
        assert((streamed.size - 400 / (1 + latency)).abs <= 2, s"throughput $latency")
      }
    }
  }

  "latency changes under traffic apply between responses" in {
    for (pipelined <- Seq(true, false)) {
      simulate(new RawTlulToSramHarness(tlul_p, 15, pipelined)) { dut =>
        val (_, random) =
          run(dut, 0, seed = 9, cycles = 4000, aProb = 0.8, dProb = 0.7, switchEvery = 7)
        checkReads(random, s"pipelined $pipelined")
        assert(random.size > 200, s"pipelined $pipelined ${random.size}")
      }
    }
  }
}
