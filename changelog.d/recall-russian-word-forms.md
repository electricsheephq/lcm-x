- Fix: `lcm_recall` finds Russian messages when the question uses another form of the word: a question with
  `серверами` or `перезапуск` now also finds `сервер` and `перезапустили`. The same holds for other languages in
  Cyrillic script. Until now only English word endings were cut off. Questions without a Cyrillic word are searched
  as before.
