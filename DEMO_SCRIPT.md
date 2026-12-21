# Three-minute demo script

Never show rows from the private dataset on screen. Start the app before recording.

**0:00 The problem.** "Households in Odisha get solar quotes from vendors who earn from the sale. We built a calculator that earns nothing from the answer."

**0:20 Calculator.** Bhubaneswar, home, 3 kW load, 350 units in summer, 250 otherwise. Press Compare sizes. Read out the size, the saving range and the payback range. Point to the time it took.

**0:50 Compare and check.** Pick another size. Show the months, then the line proving generation + import − export = use. Open the costs and click the OERC source.

**1:20 It can say no.** Set both bills to 15 units, add a quote of ₹90,000 for 1 kW. Show "Solar is not clearly worth it here", or read out the payback if it still pays.

**1:40 What the data taught us.** "70% of bills had zero generation, because the solar meter was not fitted yet. 35% of generating bills had no capacity recorded. We modelled around both."

**2:10 Results.** "On 166 unseen households, our error is 11.7 kWh a bill. The deck baseline is 49. A tougher baseline that knows the switch-on date is 36." Then say plainly that the estimate for new customers is no better than an average, which is why we show ranges.

**2:35 Solar desk.** Submit an enquiry with a made-up name and number. Open /desk, show the masked phone and requested capacity by area.

**2:50 Close.** "Rules live in one dated file. A DISCOM can update a tariff without touching code."

## Likely questions

- **Why did error fall so much?** Import, export and the switch-on date carry most of the signal. The deck baseline used none of them.
- **Does it work outside central Odisha?** Sunlight data does. The correction from real bills is from central Odisha only.
- **What if the subsidy changes?** Edit `rules.json`. The next calculation uses it.
