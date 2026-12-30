"""Plus3 rollout capture on physical GPU 5 needs additional private-pool space."""
import guard_shared as g
assert g.PHYSICAL==[2,3,4,5] and g.LIMITS==[3584,3200,3712,3072] and g.MIN_FREE_START==6200
g.LIMITS[3]=3584
g.MIN_FREE_START=6712
assert max(g.LIMITS)<8192 and g.MIN_FREE_RUNNING==1152
print('Plus3 guards (MiB):',g.LIMITS,'free at start',g.MIN_FREE_START,'free running',g.MIN_FREE_RUNNING,flush=True)
