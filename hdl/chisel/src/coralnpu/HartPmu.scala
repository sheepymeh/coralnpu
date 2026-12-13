package coralnpu

import chisel3._
import chisel3.util._
import common.{MuxOR, MuxUpTo1H}

object HpmEvent {
  val NONE                        = 0
  val LSU_REQUESTS                = 1
  val LSU_QUEUE_FULL_CYCLES       = 2
  val NO_DISPATCH_CYCLES          = 3
  val LSU_BUSY_NO_DISPATCH_CYCLES = 4
  val DTCM_READ_BYTES             = 5
  val DTCM_WRITE_BYTES            = 6
  val DTCM_CONFLICT_CYCLES        = 7
  val EXTERNAL_READ_BYTES         = 8
  val EXTERNAL_WRITE_BYTES        = 9
  val EXTERNAL_TRANSFERS          = 10
  val EXTERNAL_OCCUPANCY          = 11
  val EXTERNAL_BUSY_CYCLES        = 12
  val NO_DISPATCH_EXTERNAL_CYCLES = 13
  val LSU_BUS_TRANSFERS           = 14
  val LSU_BUS_WAIT_CYCLES         = 15
  val RVV_QUEUE_FULL_CYCLES       = 16
  val DMA_BUSY_CYCLES             = 17
  val VME_QUEUE_FULL_CYCLES       = 18
  val VME_BUSY_CYCLES             = 19
  val RETIRE_BUFFER_FULL_CYCLES   = 20

  def increments(events: HpmEvents): Seq[(Int, UInt)] = Seq(
    LSU_REQUESTS                -> events.lsuRequests,
    LSU_QUEUE_FULL_CYCLES       -> events.lsuQueueFullCycles.asUInt,
    NO_DISPATCH_CYCLES          -> events.noDispatchCycles.asUInt,
    LSU_BUSY_NO_DISPATCH_CYCLES -> events.lsuBusyNoDispatchCycles.asUInt,
    DTCM_READ_BYTES             -> events.dtcmReadBytes,
    DTCM_WRITE_BYTES            -> events.dtcmWriteBytes,
    DTCM_CONFLICT_CYCLES        -> events.dtcmConflictCycles.asUInt,
    EXTERNAL_READ_BYTES         -> events.externalReadBytes,
    EXTERNAL_WRITE_BYTES        -> events.externalWriteBytes,
    EXTERNAL_TRANSFERS          -> events.externalTransfers.asUInt,
    EXTERNAL_OCCUPANCY          -> events.externalOccupancy,
    EXTERNAL_BUSY_CYCLES        -> events.externalBusy.asUInt,
    NO_DISPATCH_EXTERNAL_CYCLES -> (events.noDispatchCycles && events.externalBusy).asUInt,
    LSU_BUS_TRANSFERS           -> events.lsuBusTransfers.asUInt,
    LSU_BUS_WAIT_CYCLES         -> events.lsuBusWaitCycles
  ) ++ events.rvvQueueFullCycles.map(RVV_QUEUE_FULL_CYCLES -> _.asUInt) ++
    events.dmaBusyCycles.map(DMA_BUSY_CYCLES -> _.asUInt) ++
    events.vmeQueueFullCycles.map(VME_QUEUE_FULL_CYCLES -> _.asUInt) ++
    events.vmeBusyCycles.map(VME_BUSY_CYCLES -> _.asUInt) ++
    Seq(RETIRE_BUFFER_FULL_CYCLES -> events.retireBufferFullCycles.asUInt)
}

// Per-cycle increments, Bool events add 0/1 without local state
class HpmEvents(p: Parameters) extends Bundle {
  val lsuRequests             = UInt(unsignedBitLength(p.instructionLanes).W)
  val lsuQueueFullCycles      = Bool()
  val noDispatchCycles        = Bool()
  val lsuBusyNoDispatchCycles = Bool()
  val dtcmReadBytes           = UInt(unsignedBitLength(p.lsuDataBytes).W)
  val dtcmWriteBytes          = UInt(unsignedBitLength(p.lsuDataBytes).W)
  val dtcmConflictCycles      = Bool()
  val externalReadBytes       = UInt(unsignedBitLength(p.lsuDataBytes).W)
  val externalWriteBytes      = UInt(unsignedBitLength(p.lsuDataBytes).W)
  val externalTransfers       = Bool()
  val externalOccupancy       = UInt(unsignedBitLength(p.lsuSlotTxidEntries + 1).W)
  val lsuBusTransfers         = Bool()
  val lsuBusWaitCycles        = UInt(unsignedBitLength(p.lsuSlotTxidEntries + 1).W)
  val rvvQueueFullCycles      = Option.when(p.enableRvv)(Bool())
  val dmaBusyCycles           = Option.when(p.enableDma)(Bool())
  val vmeQueueFullCycles      = Option.when(p.enableVme)(Bool())
  val vmeBusyCycles           = Option.when(p.enableVme)(Bool())
  val retireBufferFullCycles  = Bool()

  // Derived from occupancy so all external events share one definition of outstanding
  def externalBusy: Bool = externalOccupancy =/= 0.U
}

class HartPmuEvents(p: Parameters) extends Bundle {
  val nRetired = UInt(unsignedBitLength(p.retirementLanes).W)
  val hpm      = Option.when(p.enableHpmEvents)(new HpmEvents(p))
}

class PmuCsrRequest(p: Parameters) extends Bundle {
  val address = UInt(12.W)
  val op      = CsrOp()
  val operand = UInt(p.xlen.W)
  val write   = Bool() // Caller suppresses CSRRS/CSRRC with rs1=x0
}

class PmuCsrResponse(p: Parameters) extends Bundle {
  val readData  = UInt(p.xlen.W)
  val writeData = UInt(p.xlen.W)
}

class PmuCounterStatus extends Bundle {
  val cycle   = UInt(64.W)
  val instret = UInt(64.W)
}

/** Execute-stage access, viewed from Csr, with no handshake or additional pipeline stage
  *
  * Request carries registered command and live execute-stage operand. Read data is combinational,
  * including forwarded retirement. Write data is the effective XLEN word after RMW/legalization,
  * zero unless a valid writable request writes. Writes commit at closing edge, with reset taking
  * priority. Status exposes stored counts without forwarding
  */
class PmuCsrIO(p: Parameters) extends Bundle {
  val request  = Output(Valid(new PmuCsrRequest(p)))
  val response = Input(new PmuCsrResponse(p))
  val status   = Input(new PmuCounterStatus)
  // In or entering Debug Mode with dcsr.stopcount, freezes mcycle only so stepped instructions
  // still retire into minstret
  val stopCycle = Output(Bool())
}

// Events and counters share hart clock/reset
class HartPmu(p: Parameters) extends Module {
  require(
    p.numProgrammableHpmCounters >= 0 &&
      p.numProgrammableHpmCounters <= PmuCsrAddress.maxProgrammableCounters,
    s"numProgrammableHpmCounters must be between 0 and ${PmuCsrAddress.maxProgrammableCounters}"
  )
  require(
    !p.enableHpmEvents || p.numProgrammableHpmCounters > 0,
    "enableHpmEvents needs numProgrammableHpmCounters > 0"
  )

  val io = IO(new Bundle {
    val csr    = Flipped(new PmuCsrIO(p))
    val events = Input(new HartPmuEvents(p))
  })

  val request = io.csr.request
  val address = PmuCsrAddress.decode(request.bits.address, p.xlen)
  val write   = request.valid && request.bits.write && address.writable

  // Append subsystem event tables here, IDs drive both validation and increment selection
  val eventIncrements = Seq(0 -> 0.U) ++ io.events.hpm.toSeq.flatMap(HpmEvent.increments)
  val eventIds        = eventIncrements.map(_._1)
  require(eventIds.distinct.size == eventIds.size, "PMU event IDs must be unique")
  require(eventIds.forall(_ >= 0), "PMU event IDs must be nonnegative")
  val eventWidth = math.max(1, BigInt(eventIds.max).bitLength)

  val hpmSlots = PmuCsrAddress.firstHpmSlot until
    (PmuCsrAddress.firstHpmSlot + p.numProgrammableHpmCounters)
  val counterSlots     = Seq(PmuCsrAddress.cycleSlot, PmuCsrAddress.instretSlot) ++ hpmSlots
  val counters         = Seq.fill(counterSlots.size)(RegInit(0.U(64.W)))
  val selectors        = Seq.fill(hpmSlots.size)(RegInit(0.U(eventWidth.W))) // event selector
  val mcycle           = counters(0)
  val minstret         = counters(1)
  val mcountinhibit    = RegInit(0.U(32.W))
  val countinhibitMask =
    counterSlots.foldLeft(BigInt(0))((mask, slot) => mask.setBit(slot)).U(32.W)

  val counterSelect       = counterSlots.map(slot => address.counter && address.slot === slot.U)
  val anyCounterSelected  = counterSelect.reduce(_ || _)
  val selectorSelect      = hpmSlots.map(slot => address.selector && address.slot === slot.U)
  val anySelectorSelected = selectorSelect.foldLeft(false.B)(_ || _)

  val minstretWritten = write && address.counter && address.slot === PmuCsrAddress.instretSlot.U
  // Retirement arrives one cycle after CSR commit, including inhibit-writing instruction
  val minstretWrittenDelayed = RegNext(minstretWritten, false.B)
  val minstretInhibitDelayed = RegNext(mcountinhibit(PmuCsrAddress.instretSlot), false.B)
  val nRetired = MuxOR(!minstretWrittenDelayed && !minstretInhibitDelayed, io.events.nRetired)

  private def readWord(value: UInt): UInt =
    if (p.xlen == 32) Mux(address.high, value(63, 32), value(31, 0)) else value

  private def replaceWord(value: UInt, data: UInt): UInt =
    if (p.xlen == 32)
      Mux(address.high, Cat(data, value(31, 0)), Cat(value(63, 32), data))
    else data

  val counterValues = counterSlots.zip(counters).map { case (slot, value) =>
    if (slot == PmuCsrAddress.instretSlot) value + nRetired else value
  }
  val readData = MuxUpTo1H(
    0.U(p.xlen.W),
    counterSelect.zip(counterValues.map(readWord)) ++
      selectorSelect.zip(selectors.map(_.pad(p.xlen))) ++
      Seq(address.inhibit -> mcountinhibit.pad(p.xlen))
  )
  io.csr.response.readData := MuxOR(address.supported, readData)

  val rawWriteData = CsrOp.writeData(request.bits.op, readData, request.bits.operand)
  // Unsupported IDs disable selection instead of truncating to a supported ID
  val selectorWriteData = MuxLookup(rawWriteData, 0.U(eventWidth.W))(
    eventIds.map(id => id.U -> id.U(eventWidth.W))
  )
  val writeData = MuxUpTo1H(
    0.U(p.xlen.W),
    Seq(
      anyCounterSelected  -> rawWriteData,
      anySelectorSelected -> selectorWriteData.pad(p.xlen),
      address.inhibit     -> (rawWriteData & countinhibitMask.pad(p.xlen))
    )
  )
  io.csr.response.writeData := MuxOR(write, writeData)

  mcountinhibit := Mux(write && address.inhibit, writeData(31, 0), mcountinhibit)
  for (i <- selectors.indices) {
    selectors(i) := Mux(write && selectorSelect(i), selectorWriteData, selectors(i))
  }
  for ((slot, i) <- counterSlots.zipWithIndex) {
    val increment = slot match {
      case PmuCsrAddress.cycleSlot =>
        Mux(mcountinhibit(slot) || io.csr.stopCycle, 0.U, 1.U)
      case PmuCsrAddress.instretSlot =>
        nRetired
      case _ =>
        val selectedIncrement = MuxLookup(
          selectors(slot - PmuCsrAddress.firstHpmSlot),
          0.U
        )(
          eventIncrements.map { case (id, amount) =>
            id.U -> amount
          }
        )
        MuxOR(!mcountinhibit(slot), selectedIncrement)
    }

    // RV32 writes preserve untouched half, including retirement from older instructions
    counters(i) := MuxCase(
      counters(i),
      Seq(
        (write && counterSelect(i)) -> replaceWord(counterValues(i), writeData),
        increment.orR               -> (counters(i) + increment)
      )
    )
  }

  io.csr.status.cycle   := mcycle
  io.csr.status.instret := minstret
}
