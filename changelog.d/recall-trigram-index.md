- New: `lcm_recall` finds words inside Chinese, Japanese, Korean, Thai and Arabic messages. A question such as
  `什么时候重启服务器的？` found nothing before, because the words of these languages are not separated by spaces the word
  index could use. A second index over pieces of three characters now answers such questions. It is built in the
  background after the update and holds only messages in these scripts, where it takes one to two times the space of
  their text; a history in English does not grow. It needs SQLite 3.34 or newer; with an older one the search works as
  before.
