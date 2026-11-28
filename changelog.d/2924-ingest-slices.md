- On an eligible automatic pre-API pass, ingest stores new rows in committed slices of at most 2,000 rows and checks
  the foreground deadline between slices, so a long restart batch yields part-way and the next pass continues from
  the last committed slice. A batch whose cut a restart could read differently is stored whole, as before (#2924).
