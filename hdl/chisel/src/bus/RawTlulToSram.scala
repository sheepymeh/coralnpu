// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package bus

import chisel3._
import chisel3.util._

// maxExtraLatency > 0 adds a runtime-selected response delay, modelling SRAM with longer access
// time. Pipelined banks keep one access per cycle, others take one at a time
// New extraLatency applies once SRAM and delay stages are empty, steady traffic defers it
class RawTlulToSram(
  p: TLULParameters,
  sramAddressWidth: Int,
  maxExtraLatency: Int = 0,
  pipelined: Boolean = true
) extends Module {
  val tlul_p = p
  val io     = IO(new Bundle {
    val tl           = Flipped(new TLULHost2Device[NoUser, NoUser](tlul_p))
    val sram         = Flipped(new Sram128IO(sramAddressWidth))
    val extraLatency =
      Option.when(maxExtraLatency > 0)(Input(UInt(log2Ceil(maxExtraLatency + 1).W)))
  })

  // Output Skid Buffer (flow-through), one entry per cycle of access latency, serialized banks
  // hold one response
  val depth = if (pipelined) maxExtraLatency + 1 else 1
  val d_q = Module(new Queue(chiselTypeOf(io.tl.d.bits), entries = depth, flow = true, pipe = true))

  io.tl.d <> d_q.io.deq

  val metadata_bits = Wire(new Bundle {
    val source = UInt(tlul_p.o.W)
    val size   = UInt(tlul_p.z.W)
    val opcode = UInt(3.W)
  })
  metadata_bits.source := io.tl.a.bits.source
  metadata_bits.size   := io.tl.a.bits.size
  metadata_bits.opcode := io.tl.a.bits.opcode

  // Pipe delays the metadata by 1 cycle, driven by io.tl.a.fire
  val metadata_pipe = Pipe(io.tl.a.fire, metadata_bits, latency = 1)

  // Input handshake logic:
  // We accept request if Skid Buffer has space AND (no request is in flight OR host is ready to accept D response)
  // This prevents in-flight requests from overflowing the Skid Buffer if the host stalls.
  // similar to: d_q.io.enq.ready && (!metadata_pipe.valid || io.tl.d.ready)
  // With a delay line, every request in flight or queued needs a skid buffer entry. One credit per
  // access cycle keeps full throughput, more would let a stalled host pile up requests
  val latency = io.extraLatency.map(l => RegInit(0.U(l.getWidth.W)))
  val a_ready = latency.fold(
    d_q.io.deq.fire || (!metadata_pipe.valid && (d_q.io.count === 0.U)) // simplified with k-map
  ) { l =>
    val credits     = if (pipelined) l +& 1.U else 1.U
    val outstanding = RegInit(0.U(log2Ceil(depth + 1).W))
    outstanding := outstanding + io.tl.a.fire.asUInt - d_q.io.deq.fire.asUInt
    outstanding < credits || d_q.io.deq.fire
  }
  io.tl.a.ready := a_ready
  val can_issue = io.tl.a.valid && a_ready

  io.sram.enable := can_issue
  io.sram.write := io.tl.a.bits.opcode === TLULOpcodesA.PutFullData.asUInt || io.tl.a.bits.opcode === TLULOpcodesA.PutPartialData.asUInt
  // SRAM is word-addressed (128-bit / 16-byte words)
  io.sram.addr  := io.tl.a.bits.address >> log2Ceil(tlul_p.w)
  io.sram.wdata := io.tl.a.bits.data
  io.sram.wmask := io.tl.a.bits.mask

  // D channel response formulation
  val is_read = metadata_pipe.bits.opcode === TLULOpcodesA.Get.asUInt

  // For registered memory, we expect rvalid to be asserted 1 cycle after enable.
  val response = Wire(Valid(chiselTypeOf(io.tl.d.bits)))
  response.valid       := metadata_pipe.valid && io.sram.rvalid
  response.bits        := 0.U.asTypeOf(response.bits)
  response.bits.opcode := Mux(
    is_read,
    TLULOpcodesD.AccessAckData.asUInt,
    TLULOpcodesD.AccessAck.asUInt
  )
  response.bits.source := metadata_pipe.bits.source
  response.bits.size   := metadata_pipe.bits.size
  response.bits.data   := io.sram.rdata
  response.bits.error  := false.B
  response.bits.user   := 0.U.asTypeOf(response.bits.user)

  // Responses enter at stage latency - 1 and leave from stage 0, serialized banks hold one at a time
  // Tapping a fixed line instead replays delivered responses when latency rises
  val enq = latency
    .map { l =>
      val line = RegInit(VecInit.fill(maxExtraLatency)(0.U.asTypeOf(response)))
      for (k <- 0 until maxExtraLatency) {
        val inject = response.valid && l === (k + 1).U
        val next   = if (k + 1 < maxExtraLatency) line(k + 1) else 0.U.asTypeOf(response)
        assert(!(inject && next.valid), "Delay line collision")
        line(k) := Mux(inject, response, next)
      }
      // A latency without a stage would drop responses
      assert(io.extraLatency.get <= maxExtraLatency.U, "Extra latency above maximum")
      val idle = !line.map(_.valid).reduce(_ || _) && !metadata_pipe.valid
      l := Mux(idle, io.extraLatency.get, l)
      Mux(l === 0.U, response, line(0))
    }
    .getOrElse(response)

  // Assertion: if a response is due, d_q.io.enq must be ready
  assert(!enq.valid || d_q.io.enq.ready, "Response due but d_q is not ready")
  d_q.io.enq.valid := enq.valid
  d_q.io.enq.bits  := enq.bits
}
