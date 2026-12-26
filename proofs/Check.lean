import Lean
import Transport
import Placement
import Relaxation
import BFloat16

open Lean Sim.Transport

run_cmd
  let claims := [
    ``Pairing.take, ``Phase.fixed, ``Phase.reciprocal, ``Phase.collision_free, ``Phase.single_writer,
    ``Phase.transport, ``Closed.conserves, ``run_conserves, ``count_conserved, ``batch_project, ``batch_reindex,
    ``Sim.Placement.nearestEven, ``Sim.Placement.full, ``Sim.Placement.increasing, ``Sim.Placement.inBounds,
    ``Sim.Relaxation.sameGuards, ``Sim.Relaxation.sameSweeps, ``Sim.Relaxation.sameBuffers,
    ``Sim.Relaxation.neighborBounds,
    ``Sim.BFloat16.nearestEven, ``Sim.BFloat16.finiteRange, ``Sim.BFloat16.subnormalRange,
    ``Sim.BFloat16.normalRelativeError, ``Sim.BFloat16.roundTrip]
  for name in claims do
    for dependency in ← collectAxioms name do
      unless #[``propext, ``Classical.choice, ``Quot.sound].contains dependency do
        throwError "{name} depends on the unapproved axiom {dependency}"
