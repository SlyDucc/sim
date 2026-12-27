import Lean
import Transport
import Blocks
import Rotation
import Placement
import Relaxation
import BFloat16
import Binary32
import Thermal
import Charge
import Launch

open Lean Sim.Transport

run_cmd
  let claims := [
    ``Pairing.take, ``Phase.fixed, ``Phase.reciprocal, ``Phase.collision_free, ``Phase.single_writer,
    ``Phase.transport, ``Closed.conserves, ``run_conserves, ``count_conserved, ``batch_project, ``batch_reindex,
    ``Ownership.result,
    ``keeps_partner, ``priority, ``maximal, ``proposed,
    ``Phase.smaller, ``Phase.write_block, ``Phase.write_unlocked, ``Phase.owners,
    ``Phase.exchange_rule, ``Phase.exchange_result, ``Phase.exchange_conserves,
    ``Sim.Blocks.corner_bits, ``Sim.Blocks.phase_bits, ``Sim.Blocks.owner_site, ``Sim.Blocks.site_owner,
    ``Sim.Blocks.block_count, ``Sim.Blocks.orient_twice, ``Sim.Blocks.visits_once, ``Sim.Blocks.movement_conserves,
    ``Sim.Fluid.has_writer, ``Sim.Fluid.Writes.unique, ``Sim.Fluid.predecessor, ``Sim.Fluid.sent, ``Sim.Fluid.fixed,
    ``Sim.Fluid.meeting, ``Sim.Fluid.ownsCycle_correct, ``Sim.Fluid.Lap.fresh, ``Sim.Fluid.Lap.carried,
    ``Sim.Fluid.perform_site, ``Sim.Fluid.rotation_result, ``Sim.Fluid.rotation_conserves,
    ``Sim.Placement.nearestEven, ``Sim.Placement.full, ``Sim.Placement.increasing, ``Sim.Placement.inBounds,
    ``Sim.Relaxation.sameGuards, ``Sim.Relaxation.sameSweeps, ``Sim.Relaxation.sameBuffers,
    ``Sim.Relaxation.neighborBounds,
    ``Sim.BFloat16.nearestEven, ``Sim.BFloat16.finiteRange, ``Sim.BFloat16.subnormalRange,
    ``Sim.BFloat16.normalRelativeError, ``Sim.BFloat16.roundTrip,
    ``Sim.Binary32.nearestEven, ``Sim.Thermal.comfort, ``Sim.Thermal.justCold,
    ``Sim.Thermal.lethal, ``Sim.Thermal.fusedThresholds,
    ``Sim.Launch.blocks_cover, ``Sim.Launch.index_no_wrap, ``Sim.Launch.entry_iff,
    ``Sim.Launch.skipped, ``Sim.Launch.dispatch, ``Sim.Launch.calls_iff,
    ``Sim.Launch.tile_owner, ``Sim.Launch.clock_compose, ``Sim.Launch.clock_wrap,
    ``Sim.Charge.storage, ``Sim.Charge.quantization, ``Sim.Charge.integerTie, ``Sim.Charge.summedError,
    ``Sim.Charge.bothSigns, ``Sim.Charge.fusedChangesBoth]
  for name in claims do
    for dependency in ← collectAxioms name do
      unless #[``propext, ``Classical.choice, ``Quot.sound].contains dependency do
        throwError "{name} depends on the unapproved axiom {dependency}"
