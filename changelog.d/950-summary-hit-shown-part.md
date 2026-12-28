- Fix: `lcm_recall` shows the part of a summary that fits the question (#950, #2224). A summary hit always showed the
  first 300 characters, and the answer often stood further down. It now shows the 300 characters that hold the most
  different words of the question. If no place holds more than the beginning, the beginning stays. Which hits are
  found, and their order, stay the same.
