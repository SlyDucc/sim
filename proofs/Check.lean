import Lean
import Transport
import Rotation
import Placement
import Relaxation
import BFloat16

open Lean Sim.Transport

run_cmd
  let claims := [
    ``Pairing.take, ``Phase.fixed, ``Phase.reciprocal, ``Phase.collision_free, ``Phase.single_writer,
    ``Phase.transport, ``Closed.conserves, ``run_conserves, ``count_conserved, ``batch_project, ``batch_reindex,
    ``Ownership.result,
    ``Sim.Fluid.has_writer, ``Sim.Fluid.Writes.unique, ``Sim.Fluid.predecessor, ``Sim.Fluid.sent, ``Sim.Fluid.fixed,
    ``Sim.Fluid.meeting, ``Sim.Fluid.ownsCycle_correct, ``Sim.Fluid.Lap.fresh, ``Sim.Fluid.Lap.carried,
    ``Sim.Fluid.perform_site, ``Sim.Fluid.rotation_result, ``Sim.Fluid.rotation_conserves,
    ``Sim.Placement.nearestEven, ``Sim.Placement.full, ``Sim.Placement.increasing, ``Sim.Placement.inBounds,
    ``Sim.Relaxation.sameGuards, ``Sim.Relaxation.sameSweeps, ``Sim.Relaxation.neighborBounds,
    ``Sim.BFloat16.nearestEven, ``Sim.BFloat16.finiteRange, ``Sim.BFloat16.subnormalRange,
    ``Sim.BFloat16.normalRelativeError, ``Sim.BFloat16.roundTrip]
  for name in claims do
    for dependency in ← collectAxioms name do
      unless #[``propext, ``Classical.choice, ``Quot.sound].contains dependency do
        throwError "{name} depends on the unapproved axiom {dependency}"
