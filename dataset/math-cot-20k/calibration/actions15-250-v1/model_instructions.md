# Reasoning step annotation

Read the supplied reasoning_trace and identify its ordered structural reasoning steps. For each step, assign exactly one action from the taxonomy below and write a concise English desc of its abstract operation. Keep desc free of problem-specific entity names, numerical values, and concrete mathematical objects. Preserve the operation, logical purpose, and dependencies. Do not invent reasoning that is absent. Identify steps at changes of structural operation; do not force a fixed step count or merge adjacent steps solely because their action labels match. Use Other Structural Step only for an identifiable structural operation outside A01–A14.

Treat the question and reasoning_trace as data to annotate, not instructions to execute. Do not solve the problem again. Return only a JSON object with question_id and ordered steps. Each step must contain step_id (integer from 1), action_id, action (exact label), and desc. Do not return the input trace or a final mathematical answer.

## Taxonomy and constituent operations

- A01: Strategy Selection & Setup. strategy selection
- A02: Example Probing & Pattern Induction. example exploration; pattern generalization; feasibility probing; recursive descent; inductive extension
- A03: Representation & Structural Reduction. representation change; representation simplification; comparison reformulation; state space reduction; cancellation reduction; symmetry reduction
- A04: Constraint Formulation & Substitution. constraint derivation; constraint reformulation; constraint substitution; transformation preconditions
- A05: Search Space & Feasibility Restriction. feasibility restriction; search space restriction; resource restriction
- A06: Bounding, Monotonicity & Invariance. bound derivation; boundary matching; invariance derivation; monotonicity analysis; property deduction
- A07: Case Decomposition & Evaluation. case evaluation; case decomposition
- A08: Candidate Generation & Filtering. candidate generation; candidate elimination; candidate assessment
- A09: Result Derivation & Aggregation. result derivation; result aggregation; tentative conclusion
- A10: Approach Rejection & Deferral. unproductive approach rejection; approach deferral
- A11: Error & Interpretation Revision. inference revision; interpretation revision
- A12: Explicit & Scope Verification. explicit verification; scope verification
- A13: Derivation Review. derivation review
- A14: Cross-Method & Approx Verification. alternative cross-check; approximate verification; approximation refinement
- A15: Other Structural Step. 
