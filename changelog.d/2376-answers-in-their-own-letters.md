- Changed: LCM-X's tools now answer in the letters of the text instead of `\uXXXX` codes. The same answer is shorter for
  every language with letters outside ASCII, by about a quarter in Russian and Arabic, and it decodes to the same
  content. An answer in plain ASCII does not change by a byte (Refs #2376).
