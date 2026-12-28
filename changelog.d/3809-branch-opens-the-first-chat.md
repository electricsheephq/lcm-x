- In a chat made with `/branch`, the agent can now open what stands behind the copied summary: `lcm_expand` finds it by its
  number, and then the large tool results named in the opened messages, up to the point where you branched. Answers from
  the first chat say where that point is (`branch_point_store_id`). This also works in branches made before the update
  (#3809).
