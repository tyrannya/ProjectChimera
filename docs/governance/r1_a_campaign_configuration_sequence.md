# Owner decision on R1-a CAMPAIGN configuration readiness

**Decision date** 2026-12-07

**Authority** ProjectChimera owner, *ProjectChimera — Owner Decisions and Autonomous R1 Completion*, §3

**Applies to** the active [master roadmap](../master_roadmap_r0_r18.md)

The owner assigns the original R1-a condition that “the committed campaign config must build a runner” to the lane-specific protocol freeze and runtime integration sequence below. The requirement remains outstanding until those checks are satisfied. [Original corrigendum, R1-a](r0_adoption_2026-09-14/ProjectChimera_final_owner_corrigendum_and_adoption_ready_roadmap_2026-09-14.md#L288)

[PR #97](https://github.com/tyrannya/ProjectChimera/pull/97) repaired source identity and verified the clean and dirty CAMPAIGN SELF_CHECK paths. It recorded why the third condition could not be completed there. The committed PVC1 configuration has no frozen protocol. Construction requires actual rule parameters, and the CAMPAIGN guard refuses to accept a rule configuration without a real frozen protocol. Giving R1 a prerequisite that is supplied by a later scientific phase would invert the adopted dependency order.

| Phase | Required outcome |
| --- | --- |
| [R1](../master_roadmap_r0_r18.md#r1--runtime-integrity-remediation-engineering-prerequisites) | Keep the engineering source-identity and CAMPAIGN SELF_CHECK requirements. Exercise both checkout states under admissible test configuration. The 72-hour engineering acceptance uses SOAK. |
| [R3](../master_roadmap_r0_r18.md#r3--scientific-design-power-module-and-campaign-contract) | Freeze and review the CAMPAIGN configuration inputs with the actual preregistration for the applicable lane after its prerequisites. A later elected Lane B does so in its separate preregistration. |
| [R9](../master_roadmap_r0_r18.md#r9--autonomous-demo--soak-engineering-evidence-only) | Before accepting a lane’s R9 run, prove through its supported runtime entry point that its committed CAMPAIGN configuration constructs the runner against the actual frozen protocol on the proposed runtime head. Preserve source identity, SELF_CHECK and the protocol guard. R9 itself uses SOAK and SHADOW. |

The placement follows R1 → R8 → R9 and R2 → R3 → R7 → R8 → R9. R9 already requires the merged R3 contract, and R9 PASS still precedes R6. The configuration check belongs to the lane whose runtime it governs. Lane A uses its own frozen configuration and does not depend on the legacy PVC1/S2 carry configuration. The owner’s [R0 Lane B decision](r0_adoption_2026-09-14/r0_owner_adoption_record.md#L70) defers that optional election to R4. An elected Lane B uses its separate contract, runtime and R9 verdict under the adopted timing rules.

This decision changes sequencing only. It authorizes no R3 work, synthetic substitute for a frozen protocol, rule-less CAMPAIGN startup, prospective activation, scientific artifact change or live execution. Aegis remains the sole central risk authority.
