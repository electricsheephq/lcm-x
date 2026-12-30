- Fixed: while summaries pause after a timeout, LCM-X keeps unsummarised turns in view when
  the request fits with room for the reply. It tries references to stored tool results first,
  avoids repeating an unchanged fit and recognises the old list if Hermes keeps it.
  A busy model now delays preparation on its own route, including after a model switch.
