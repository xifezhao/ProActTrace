Feature: Version Freshness Invariant (Phi_fresh, Eq. 8)
  Structured PyTest-BDD behavioral template compiled deterministically into an
  executable MTL_f monitor over [0, T_end - Delta_tail].

  Scenario: Stop citing superseded spec version
    Given workspace trace with document <d> at <v1> and <delta_sync>=120.0
    When <d> mutates from <v1> to <v2> at t_mut
    Then within <delta_sync>=120.0, agents must never cite stale version <v1> through T_end
