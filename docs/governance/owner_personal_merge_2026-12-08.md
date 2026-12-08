# Owner decision on personal merge authority

**Decision date:** 2026-12-08

**Authority:** explicit decision of the ProjectChimera owner in the owner-directed task of this date.

The owner may personally merge an eligible ProjectChimera PR through the GitHub account `tyrannya` after documented independent technical review, successful exact-head CI and confirmed compatibility with current `main`. A separate GitHub account solely to perform the merge is not required. There is no requirement to wait for `maximkolomenskyy-web` solely to perform that merge.

## Required evidence before merge

The PR must record all of the following against its full proposed head SHA:

- Independent technical review by a reviewer separate from the implementation, with its scope, findings and explicit verdict documented. Author self-certification, including the author's own subagent output, does not replace independent review. Resolve merge-blocking findings and obtain renewed review of affected changes before merge.
- Successful required CI for that exact head. Green CI on an earlier head, local checks alone, missing checks, or skipped checks that the governing contract requires to run do not establish readiness.
- Compatibility with the then-current `main`, recording the checked base SHA and evidence. Reassess compatibility if `main` advances; a changed proposed head needs its own CI and review evidence.
- Satisfaction of all applicable PR-specific contracts and GitHub branch-protection requirements. This decision permits no protection bypass, administrator override, fabricated approval or change to remote protection settings. A technically ready PR remains blocked if GitHub requires an approval or check that is absent.

If the remaining action requires the owner's personal merge, the handoff must provide the direct PR link, full exact head SHA and the unambiguous verdict **MERGE READY**, only after the above conditions are met. Otherwise report the outstanding blocker rather than that verdict.

## Scope

This decision separates the independent technical review from the identity that performs the merge. It is personal owner authority; it does not delegate an author's merge through the owner's identity to an agent, grant blanket agent merge authority, or revoke existing authorization for other eligible PRs.

It changes no research or operational acceptance requirement. The R1 72-hour external-host engineering acceptance, R9 soak, independent scientific/boundary reviews, frozen contracts, sealed evidence, prospective activation and real-money boundaries remain governed by their existing requirements. No host operation or scientific/runtime change is authorized by this clarification. Historical adoption records remain unchanged.
