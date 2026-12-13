package coralnpu

import chisel3._
import chisel3.reflect.DataMirror
import chisel3.simulator.scalatest.ChiselSim
import org.scalatest.freespec.AnyFreeSpec

class HartPmuSpec extends AnyFreeSpec with ChiselSim {
  private def initDut(dut: HartPmu): Unit = {
    dut.io.csr.request.valid.poke(false.B)
    dut.io.csr.request.bits.address.poke(0.U)
    dut.io.csr.request.bits.op.poke(CsrOp.CSRRW)
    dut.io.csr.request.bits.operand.poke(0.U)
    dut.io.csr.request.bits.write.poke(false.B)
    dut.io.csr.stopCycle.poke(false.B)
    dut.io.events.nRetired.poke(0.U)
    dut.io.events.hpm.foreach { events =>
      DataMirror.collectLeafMembers(events).foreach {
        case b: Bool => b.poke(false.B)
        case u: UInt => u.poke(0.U)
      }
    }
    dut.clock.step()
  }

  // Writes commit directly at PMU boundary
  private def writeCsr(
    dut: HartPmu,
    address: CsrAddress.Type,
    value: BigInt
  ): Unit = {
    dut.io.csr.request.valid.poke(true.B)
    dut.io.csr.request.bits.address.poke(address.litValue.U)
    dut.io.csr.request.bits.op.poke(CsrOp.CSRRW)
    dut.io.csr.request.bits.operand.poke(value.U)
    dut.io.csr.request.bits.write.poke(true.B)
    dut.clock.step()
    dut.io.csr.request.bits.write.poke(false.B)
  }

  "HPM events and PMU update ordering" in {
    val p = new Parameters
    p.numProgrammableHpmCounters = 4
    p.enableHpmEvents = true
    p.enableRvv = true
    p.enableDma = true
    p.enableVme = true
    simulate(new HartPmu(p)) { dut =>
      initDut(dut)

      def readCsr(address: CsrAddress.Type): BigInt = {
        dut.io.csr.request.bits.address.poke(address.litValue.U)
        dut.io.csr.response.readData.peek().litValue
      }

      def hpm: BigInt = {
        val low = readCsr(CsrAddress.MHPMCOUNTER3)
        low | (readCsr(CsrAddress.MHPMCOUNTER3H) << 32)
      }

      // Drive all sources to check selector isolation and increment sizes
      val events = dut.io.events.hpm.get
      events.lsuRequests.poke(3.U)
      events.lsuQueueFullCycles.poke(true.B)
      events.noDispatchCycles.poke(true.B)
      events.lsuBusyNoDispatchCycles.poke(true.B)
      events.dtcmReadBytes.poke(p.lsuDataBytes.U)
      events.dtcmWriteBytes.poke(17.U)
      events.dtcmConflictCycles.poke(true.B)
      events.externalReadBytes.poke(5.U)
      events.externalWriteBytes.poke(9.U)
      events.externalTransfers.poke(true.B)
      events.externalOccupancy.poke(2.U)
      events.lsuBusTransfers.poke(true.B)
      events.lsuBusWaitCycles.poke(6.U)
      events.rvvQueueFullCycles.get.poke(true.B)
      events.dmaBusyCycles.get.poke(true.B)
      events.vmeQueueFullCycles.get.poke(true.B)
      events.vmeBusyCycles.get.poke(true.B)
      events.retireBufferFullCycles.poke(true.B)
      val inhibitAll = 0x7d
      val enableHpm3 = 0x75
      writeCsr(dut, CsrAddress.MCOUNTINHIBIT, inhibitAll)

      // Disabled and unsupported selectors must not accumulate active events
      def count(id: Int): BigInt = {
        writeCsr(dut, CsrAddress.MHPMEVENT3, id)
        writeCsr(dut, CsrAddress.MHPMCOUNTER3, 0)
        writeCsr(dut, CsrAddress.MCOUNTINHIBIT, enableHpm3)
        dut.clock.step(3)
        writeCsr(dut, CsrAddress.MCOUNTINHIBIT, inhibitAll)
        hpm
      }
      val cases = Seq(
        HpmEvent.NONE                        -> 0,
        HpmEvent.LSU_REQUESTS                -> 3,
        HpmEvent.LSU_QUEUE_FULL_CYCLES       -> 1,
        HpmEvent.NO_DISPATCH_CYCLES          -> 1,
        HpmEvent.LSU_BUSY_NO_DISPATCH_CYCLES -> 1,
        HpmEvent.DTCM_READ_BYTES             -> p.lsuDataBytes,
        HpmEvent.DTCM_WRITE_BYTES            -> 17,
        HpmEvent.DTCM_CONFLICT_CYCLES        -> 1,
        HpmEvent.EXTERNAL_READ_BYTES         -> 5,
        HpmEvent.EXTERNAL_WRITE_BYTES        -> 9,
        HpmEvent.EXTERNAL_TRANSFERS          -> 1,
        HpmEvent.EXTERNAL_OCCUPANCY          -> 2,
        HpmEvent.EXTERNAL_BUSY_CYCLES        -> 1,
        HpmEvent.NO_DISPATCH_EXTERNAL_CYCLES -> 1,
        HpmEvent.LSU_BUS_TRANSFERS           -> 1,
        HpmEvent.LSU_BUS_WAIT_CYCLES         -> 6,
        HpmEvent.RVV_QUEUE_FULL_CYCLES       -> 1,
        HpmEvent.DMA_BUSY_CYCLES             -> 1,
        HpmEvent.VME_QUEUE_FULL_CYCLES       -> 1,
        HpmEvent.VME_BUSY_CYCLES             -> 1,
        HpmEvent.RETIRE_BUFFER_FULL_CYCLES   -> 1,
        0xff                                 -> 0
      )
      for ((id, amount) <- cases) {
        assert(count(id) == 4 * amount)
        assert(readCsr(CsrAddress.MHPMEVENT3) == (if (amount == 0) 0 else id))
      }

      // Derived external events need outstanding requests
      events.externalOccupancy.poke(0.U)
      assert(count(HpmEvent.EXTERNAL_BUSY_CYCLES) == 0)
      assert(count(HpmEvent.NO_DISPATCH_EXTERNAL_CYCLES) == 0)
      events.externalOccupancy.poke(2.U)

      // Enable and selector writes take effect after their commit edge
      writeCsr(dut, CsrAddress.MHPMEVENT3, HpmEvent.LSU_REQUESTS)
      writeCsr(dut, CsrAddress.MCOUNTINHIBIT, enableHpm3)
      assert(hpm == 0)

      writeCsr(dut, CsrAddress.MHPMEVENT3, HpmEvent.LSU_QUEUE_FULL_CYCLES)
      assert(hpm == 3)
      dut.clock.step()
      assert(hpm == 4)
      writeCsr(dut, CsrAddress.MCOUNTINHIBIT, inhibitAll)
      assert(hpm == 5)
      dut.clock.step(3)
      assert(hpm == 5)

      // Software counter writes win over simultaneous events
      writeCsr(dut, CsrAddress.MCOUNTINHIBIT, enableHpm3)
      writeCsr(dut, CsrAddress.MHPMCOUNTER3, 99)
      assert(hpm == 99)
      dut.clock.step()
      assert(hpm == 100)
      writeCsr(dut, CsrAddress.MCOUNTINHIBIT, inhibitAll)

      // Exercise RV32 carry and full 64-bit wrap with one increment
      val initial = BigInt("fffffffffffffffe", 16)
      writeCsr(dut, CsrAddress.MHPMCOUNTER3, initial & 0xffffffffL)
      writeCsr(dut, CsrAddress.MHPMCOUNTER3H, initial >> 32)
      writeCsr(dut, CsrAddress.MHPMEVENT3, HpmEvent.LSU_REQUESTS)
      writeCsr(dut, CsrAddress.MCOUNTINHIBIT, enableHpm3)
      dut.clock.step()
      events.lsuRequests.poke(0.U)
      assert(hpm == 1)
      writeCsr(dut, CsrAddress.MCOUNTINHIBIT, inhibitAll)

      // Reset clears event selection as well as accumulated count
      dut.reset.poke(true.B)
      dut.clock.step()
      dut.reset.poke(false.B)
      assert(readCsr(CsrAddress.MHPMEVENT3) == 0)
      assert(hpm == 0)
    }
  }

  "HPM events need a programmable counter" in {
    val p = new Parameters
    p.enableHpmEvents = true
    assertThrows[IllegalArgumentException](circt.stage.ChiselStage.emitCHIRRTL(new HartPmu(p)))
  }

  "Disabling HPM events preserves generic counters" in {
    val p = new Parameters
    p.numProgrammableHpmCounters = 1
    p.enableHpmEvents = false
    assert(!p.augmentId(1).enableHpmEvents)
    assert(
      EmitParametersHeader(p)
        .replaceAll("\\s+", " ")
        .contains("#define KP_enableHpmEvents false")
    )
    simulate(new HartPmu(p)) { dut =>
      initDut(dut)
      assert(dut.io.events.hpm.isEmpty)

      // Every memory selector legalizes to disabled event 0
      for (event <- 1 to HpmEvent.RETIRE_BUFFER_FULL_CYCLES) {
        writeCsr(dut, CsrAddress.MHPMEVENT3, event)
        dut.io.csr.response.readData.expect(0.U)
      }

      // HPM storage remains software-writable without event sources
      writeCsr(dut, CsrAddress.MHPMCOUNTER3, 99)
      val before = dut.io.csr.status.cycle.peek().litValue
      dut.io.events.nRetired.poke(2.U)
      dut.clock.step(3)
      dut.io.csr.response.readData.expect(99.U)
      dut.io.csr.status.cycle.expect((before + 3).U)
      dut.io.csr.status.instret.expect(6.U)
    }
  }

  for (xlen <- Seq(32, 64)) {
    s"RV$xlen PMU retirement forwarding and reset" in {
      val p = new Parameters(xlen = xlen)
      p.numProgrammableHpmCounters = 1
      simulate(new HartPmu(p)) { dut =>
        initDut(dut)

        // A counter write wins over the concurrent cycle increment
        writeCsr(dut, CsrAddress.MCYCLE, 99)
        dut.io.csr.status.cycle.expect(99.U)
        dut.clock.step()
        dut.io.csr.status.cycle.expect(100.U)
        writeCsr(dut, CsrAddress.MCOUNTINHIBIT, 1)

        // Counter writes suppress retirement of the writing instruction
        writeCsr(dut, CsrAddress.MHPMCOUNTER3, 99)
        writeCsr(dut, CsrAddress.MINSTRET, 64)
        dut.io.events.nRetired.poke(1.U)
        dut.clock.step()
        dut.io.csr.status.instret.expect(64.U)

        // RMW uses forwarded retirement, host status still exposes stored count
        dut.io.events.nRetired.poke(2.U)
        dut.io.csr.request.bits.address.poke(CsrAddress.MINSTRET.litValue.U)
        dut.io.csr.request.bits.op.poke(CsrOp.CSRRS)
        dut.io.csr.request.bits.operand.poke(8.U)
        dut.io.csr.request.bits.write.poke(true.B)
        dut.io.csr.status.instret.expect(64.U)
        dut.io.csr.response.readData.expect(66.U)
        dut.io.csr.response.writeData.expect(74.U)
        dut.clock.step()
        dut.io.csr.status.instret.expect(74.U)
        dut.io.csr.request.bits.write.poke(false.B)
        dut.io.events.nRetired.poke(1.U)
        dut.clock.step()
        dut.io.csr.status.instret.expect(74.U)

        if (xlen == 32) {
          // Partial writes preserve retirement from older instructions in untouched half
          dut.io.events.nRetired.poke(0.U)
          writeCsr(dut, CsrAddress.MINSTRETH, 0)
          writeCsr(dut, CsrAddress.MINSTRET, BigInt("ffffffff", 16))
          dut.clock.step()
          dut.io.events.nRetired.poke(1.U)
          writeCsr(dut, CsrAddress.MINSTRET, 7)
          dut.io.csr.status.instret.expect(((BigInt(1) << 32) | 7).U)
          dut.clock.step()
          dut.io.csr.status.instret.expect(((BigInt(1) << 32) | 7).U)

          dut.io.events.nRetired.poke(2.U)
          writeCsr(dut, CsrAddress.MINSTRETH, 3)
          dut.io.csr.status.instret.expect(((BigInt(3) << 32) | 9).U)
          dut.clock.step()
          dut.io.csr.status.instret.expect(((BigInt(3) << 32) | 9).U)
        }

        // Reset overrides writes and retirement, clearing delayed controls too
        dut.io.csr.request.bits.write.poke(true.B)
        dut.io.events.nRetired.poke(3.U)
        dut.reset.poke(true.B)
        dut.clock.step()
        dut.io.csr.status.cycle.expect(0.U)
        dut.io.csr.status.instret.expect(0.U)
        dut.io.csr.request.bits.address.poke(CsrAddress.MHPMCOUNTER3.litValue.U)
        dut.io.csr.response.readData.expect(0.U)
        dut.io.csr.request.bits.write.poke(false.B)
        dut.io.events.nRetired.poke(1.U)
        dut.reset.poke(false.B)
        dut.clock.step()
        dut.io.csr.status.cycle.expect(1.U)
        dut.io.csr.status.instret.expect(1.U)
      }
    }
  }
}
