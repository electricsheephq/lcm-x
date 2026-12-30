- Fix: When instructions and tools take up much of the window, LCM-X can
  summarize more history between turns. It keeps the last exchange and your
  follow-up together when they fit within 24,000 tokens. Running tool turns
  and larger exchanges use the same limits as before (#2879, #1123).
