- Changed: LCM-X's tools now answer in the letters of the text instead of `\uXXXX` codes. The same answer is shorter for
  every language with letters outside ASCII, most of all Arabic and Russian, and it decodes to the same content. An
  answer in plain ASCII does not change by a byte (#2376).
