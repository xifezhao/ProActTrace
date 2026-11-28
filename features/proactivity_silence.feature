Feature: Conflict-Free Proactivity and Silence Invariant (Phi_proact, Eq. 9)
  Structured PyTest-BDD behavioral template compiled deterministically into an
  executable MTL_f monitor enforcing Delta_look >= Delta_SLA (Proposition 1).

  Scenario: Timely alert, cooldown, and mute
    Given annotated need <e> and parameters <delta_sla>=300.0, <delta_look>=360.0, <delta_cool>=600.0, <delta_mute>=1800.0
    When <e> arises outside mute and cooldown
    Then an agent acts within <delta_sla>=300.0
    And no ungrounded alert occurs without <e> in <delta_look>=360.0
    And no duplicate alert occurs within <delta_cool>=600.0
    And no alert occurs within <delta_mute>=1800.0 of Dismiss(<e>)
