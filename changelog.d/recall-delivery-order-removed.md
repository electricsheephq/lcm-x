- Removed: `LCM_RECALL_DELIVERY_ORDER=time` (hits oldest first in place of best first). It was off by default and no
  test showed that it helps. Each hit says with `event_time` or `stored` how old it is.
