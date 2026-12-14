"""Gasoline price guidance used by the paired household simulation."""
import json

import run_gemma as gemma


ORIGINAL_BLOCK = (
    "Start with typical driving needs for this season. Use the current quote and past purchases "
    "to decide whether to maintain, defer, or increase fuel use. "
)

ANCHOR = "Use the seasonal reference when there is no reason to adjust."

ROUGH = "Treat the seasonal reference as a rough guide. Choose the quantity based on the current price, the budget, and the purchase history."

GUIDANCE = (
    "Separate essential driving from optional trips. Use the same-season reference gallons as your starting amount. "
    "Earlier quarters help you assess normal variation; a different quarter's gallons are not a new driving plan. "
    "Compare today's quote with the reference price while holding driving needs fixed. "
    "A higher price can justify deferring optional trips or fuel purchases; a lower price can allow more optional use. "
    "If there is little flexible use or no price difference, it is reasonable to stay near the same amount. "
    "For about a 10% price change alone, consider a modest adjustment of roughly 1–5% if warranted. "
    "Keep smaller price effects modest and reassess for larger gaps. Use a larger adjustment only with a material "
    "change in driving needs or a binding budget. Before returning, check that the number represents the whole quarter. "
    "For example, 123.45 gallons is the integer 12345, and 200 gallons is the integer 20000. "
)

def guide_prompt(prompt):
    assert prompt.count(ORIGINAL_BLOCK)==1
    candidates=[text for text in (ANCHOR,ROUGH) if ORIGINAL_BLOCK+text+" " in prompt]
    assert len(candidates)==1
    return prompt.replace(ORIGINAL_BLOCK+candidates[0]+" ",GUIDANCE,1)

def body_with_guidance(body):
    packet=json.loads(body)
    packet["messages"][0]["content"]=guide_prompt(packet["messages"][0]["content"])
    return gemma.encode(packet)
