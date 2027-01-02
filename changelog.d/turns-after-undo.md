- Fix: after `/undo`, asking Hermes to `/compress` a chat that was already short enough could make LCM-X miss
  the next question and answer. LCM-X now saves those messages as soon as they arrive when Hermes supplies
  message IDs and LCM-X uses them. The turns you undid stay in memory as before.
