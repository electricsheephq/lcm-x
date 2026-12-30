- Fix: a moved or restored Hermes profile can find its stored message ids again in both shadow and on mode
  when the database pair identifies the original profile. Once the profile saves a new turn there, editing or
  deleting the first message or repairing `state.db` in place no longer changes which ids it uses.
  Keep the profile's own `lcm.db`, `state.db` and `lcm-large-outputs/` together.
