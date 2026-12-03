"""Fault catalogue: the ground-truth space of maintenance problems.

Each fault has a trade, an urgency class, a fair price (USD), and tenant phrasings.
Phrase set "A" is used to train the triage classifier; set "B" uses different
vocabulary and is used (a) as a held-out test for the classifier and (b) for the
benchmark tasks, so the classifier is always evaluated out-of-distribution.
"""
from __future__ import annotations

TRADES = ["plumbing", "electrical", "hvac", "appliance", "pest", "locksmith", "general"]
URGENCY = ["routine", "urgent", "emergency"]

# id: (trade, urgency, fair_price, A phrasings, B phrasings, vague phrasing (emergencies), detail)
_F = {}


def _add(fid, trade, urg, fair, A, B, detail, vague=None):
    _F[fid] = dict(id=fid, trade=trade, urgency=urg, fair=fair, A=A, B=B, vague=vague, detail=detail,
                   emergency=(urg == "emergency"))


_add("leaky_tap", "plumbing", "routine", 120,
     ["the kitchen tap keeps dripping", "water dripping from the bathroom faucet all night", "faucet in the sink will not stop leaking"],
     ["there is a constant plink plink from the sink tap", "tap won't shut off completely, wasting water"],
     dict(where="kitchen sink", since="about a week", photo="photo shows a tap with a small steady drip and a wet ring around the base"))
_add("clogged_drain", "plumbing", "routine", 150,
     ["bathroom sink is clogged and the water drains very slowly", "the shower drain is blocked", "kitchen sink full of standing water, drain blocked"],
     ["water pools around my feet in the shower and takes ages to go down", "sink empties at a crawl and gurgles"],
     dict(where="bathroom", since="three days", photo="photo shows standing grey water in a shower tray"))
_add("burst_pipe", "plumbing", "emergency", 450,
     ["a pipe burst under the sink and water is spraying everywhere", "pipe has burst in the wall and the floor is flooding", "burst water pipe, the room is flooding fast"],
     ["something snapped behind the cabinet and water is gushing out", "water is pouring out of the wall and soaking the carpet"],
     dict(where="under kitchen sink", since="ten minutes", photo="photo shows water jetting from a split pipe", safety="YES: water is spraying and spreading across the floor"),
     vague="there is a lot of water in the kitchen")
_add("no_hot_water", "plumbing", "urgent", 280,
     ["no hot water in the apartment since yesterday", "the water heater is not working, only cold water", "boiler seems dead, showers are freezing"],
     ["every tap runs ice cold since last night", "the geyser has stopped heating"],
     dict(where="whole unit", since="one day", photo="photo shows a water heater with a dark display and no flame"))
_add("toilet_overflow", "plumbing", "urgent", 200,
     ["toilet is overflowing and will not flush", "the toilet keeps running and is blocked", "toilet bowl filling up and about to spill over"],
     ["the loo is backing up every time we flush", "bowl rises to the rim and doesn't go down"],
     dict(where="bathroom", since="two hours", photo="photo shows a toilet bowl filled to the brim"))
_add("dead_outlet", "electrical", "routine", 130,
     ["the power outlet in the bedroom is dead", "wall socket does not work anymore", "nothing works when I plug into the living room outlet"],
     ["my charger gets no power from the socket by the bed", "plug point went dead, other rooms fine"],
     dict(where="bedroom", since="two days", photo="photo shows a standard wall socket with a phone charger plugged in"))
_add("sparking_outlet", "electrical", "emergency", 220,
     ["the outlet is sparking and there is a burning smell", "sparks came out of the socket and it smells like smoke", "wall plug is hot, crackling and smoking"],
     ["I saw a flash from the power point and now it smells scorched", "the switch plate is blackened and giving off a burnt odour"],
     dict(where="living room", since="just now", photo="photo shows a blackened socket plate with scorch marks", safety="YES: sparks and a burning smell from the socket"),
     vague="there is a strange smell near the wall plug in the lounge")
_add("breaker_trips", "electrical", "urgent", 250,
     ["the circuit breaker keeps tripping when I use the oven", "power cuts out in half the apartment repeatedly", "fuse box trips every time the kettle goes on"],
     ["half the flat goes dark whenever two appliances run", "the main switch flips off by itself"],
     dict(where="kitchen circuit", since="three days", photo="photo shows a breaker panel with one switch in the off position"))
_add("flickering_lights", "electrical", "routine", 140,
     ["lights flicker in the hallway", "ceiling light keeps flickering on and off", "the bulbs in the living room blink constantly"],
     ["the lamp circuit pulses and buzzes slightly", "light fitting shimmers and hums"],
     dict(where="hallway", since="a week", photo="photo shows a ceiling light fitting"))
_add("ac_not_cooling", "hvac", "urgent", 380,
     ["the air conditioner is running but not cooling at all", "AC blows warm air and the apartment is boiling", "air conditioning unit stopped cooling"],
     ["the split unit hums but the room stays hot as an oven", "cool air stopped coming out of the wall unit"],
     dict(where="bedroom", since="two days", photo="photo shows an AC unit with a green light and a frost-free coil"))
_add("heater_no_heat", "hvac", "urgent", 420,
     ["the heating is not working and it is freezing", "radiator stays cold, no heat in the flat", "furnace will not start"],
     ["the whole place is icy, the heater does nothing", "warm air never comes from the vents"],
     dict(where="whole unit", since="one day", photo="photo shows a thermostat reading 10 degrees"))
_add("thermostat_fault", "hvac", "routine", 160,
     ["thermostat screen is blank", "the thermostat does not respond to buttons", "temperature control panel is stuck"],
     ["the wall control shows nothing and ignores me", "climate dial reads wrong temperature"],
     dict(where="hallway", since="four days", photo="photo shows a thermostat with a blank display"))
_add("gas_smell", "hvac", "emergency", 280,
     ["I can smell gas in the kitchen", "strong gas odour near the stove and heater", "smells like leaking gas, headache and dizzy"],
     ["rotten egg smell is coming from near the cooker", "there is a sulphur stench by the boiler"],
     dict(where="kitchen", since="thirty minutes", photo="photo shows a gas stove with the knobs off", safety="YES: strong gas smell near the stove"),
     vague="there is an odd smell in the kitchen")
_add("fridge_warm", "appliance", "urgent", 320,
     ["the fridge is not cooling and food is spoiling", "refrigerator stopped getting cold", "freezer thawing, fridge warm"],
     ["the icebox is lukewarm and the milk turned", "cold box stopped working overnight"],
     dict(where="kitchen", since="one day", photo="photo shows a fridge with the interior light on and a thermometer reading 14 degrees"))
_add("washer_leak", "appliance", "routine", 210,
     ["washing machine leaks water onto the floor", "the washer puddles water during the spin cycle", "laundry machine is leaking from the door"],
     ["a pool forms under the front loader every wash", "clothes washer drips from the bottom seam"],
     dict(where="laundry nook", since="a week", photo="photo shows a small puddle in front of a washing machine"))
_add("oven_broken", "appliance", "routine", 240,
     ["the oven does not heat up", "stove burner won't light and oven is cold", "oven stays cold even at maximum"],
     ["baking tray comes out raw, the cooker never gets warm", "range element stays dark"],
     dict(where="kitchen", since="three days", photo="photo shows an oven dial set to 220 with a cold interior"))
_add("cockroaches", "pest", "routine", 180,
     ["cockroaches in the kitchen cupboards", "we keep seeing roaches at night", "bugs crawling around the sink every evening"],
     ["little brown insects scatter when I switch the light on", "creepy crawlies under the fridge"],
     dict(where="kitchen", since="two weeks", photo="photo shows several small brown insects near a baseboard"))
_add("rodents", "pest", "urgent", 260,
     ["there are rats in the ceiling and I heard scratching", "mouse droppings found in the pantry", "a rat ran across the living room floor"],
     ["something is gnawing in the walls and leaving droppings", "rodent scurrying behind the cupboards"],
     dict(where="pantry", since="four days", photo="photo shows dark droppings on a shelf"))
_add("lockout", "locksmith", "urgent", 150,
     ["I am locked out of my apartment", "lost my keys and cannot get in", "key broke in the front door lock"],
     ["I am stuck outside and the door won't open with my key", "spare key snapped inside the cylinder"],
     dict(where="front door", since="now", photo="photo shows a door lock with a broken key stub"))
_add("broken_lock", "locksmith", "urgent", 190,
     ["the door lock is jammed and will not turn", "bedroom door lock is broken", "front door deadbolt is loose and does not secure"],
     ["the latch spins freely and the door can't be locked", "bolt sticks halfway and won't engage"],
     dict(where="front door", since="two days", photo="photo shows a deadbolt hanging loose from the door"))
_add("paint_peeling", "general", "routine", 300,
     ["paint is peeling off the bedroom ceiling", "wall plaster is cracking and flaking", "bathroom wall paint bubbling and peeling"],
     ["the finish on the ceiling is lifting in sheets", "plaster crumbles when I touch the wall"],
     dict(where="bedroom ceiling", since="a month", photo="photo shows flaking paint and a hairline crack"))
_add("door_hinge", "general", "routine", 110,
     ["the wardrobe door hinge is broken", "bedroom door sags and scrapes the floor", "cabinet door hanging off its hinge"],
     ["the closet door dropped on one side and won't close", "hinge screw pulled out of the frame"],
     dict(where="bedroom", since="a week", photo="photo shows a door sagging on one hinge"))
_add("window_stuck", "general", "routine", 130,
     ["window is stuck and will not open", "the window handle snapped off", "bedroom window will not close properly"],
     ["the sash is jammed shut and draughty", "glass pane rattles and the catch is gone"],
     dict(where="bedroom", since="two weeks", photo="photo shows a window with a broken handle"))

FAULTS = _F
FAULT_IDS = list(_F)


def fault(fid: str) -> dict:
    return _F[fid]
