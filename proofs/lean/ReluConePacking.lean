import AsymmetricRecovery
import AvoidingDelsarteLP
import CertifiedAvoidingCatalog
import SigmaConeAndRouterBounds

/-!
# ReLU-Cone Packing Umbrella Library (`ReluConePacking.lean`)

Single-import umbrella module exporting all four positive Pure-`Init` Lean 4.37.0 proof modules:
- `AsymmetricRecovery` (`ReLUCone.AsymmetricRecovery`, Theorem T1)
- `AvoidingDelsarteLP` (`ReLUCone.AvoidingDelsarteLP`, Theorem T2)
- `SigmaConeAndRouterBounds` (`ReLUCone.SigmaConeAndRouterBounds`, Theorem T3)
- `CertifiedAvoidingCatalog` (`ReLUCone.CertifiedAvoidingCatalog`, Finite `(a,b)`-Avoiding Code Catalog)

for minimal-import `Challenge.lean` verification and multi-kernel `lean4export` replay.
-/
