# 3-minute pitch script

Strict 3-minute limit per the hackathon rules — no extra time given. Practice with a timer; this script is paced for ~2:50 to leave a small buffer. Roughly 4 sentences ≈ 20 seconds when spoken at a normal pace — trim from the middle sections first if you're running long, not from the opening or the ask.

---

**[0:00–0:20] Hook + problem]**

"Every fixed-timer traffic signal in this city is guessing. It gives Lane 1 thirty seconds whether it has two cars or twenty, whether an ambulance is stuck behind it or not. Nagpur's traffic isn't fixed-cycle-shaped — it's dense, mixed, and unpredictable. We built a system that watches the intersection instead of guessing."

**[0:20–0:55] What it is**

"This is a camera-based adaptive traffic signal controller. One camera, four lanes. We use YOLOv8 to detect and count vehicles in each lane in real time — classifying them as two-wheelers, four-wheelers, or heavy transport — and ByteTrack to follow individual vehicles across frames so we can estimate how fast traffic is actually moving in each lane."

**[0:55–1:35] How the decision works**

"That data feeds a rule engine that decides which lane gets green next, and for how long. Denser lanes get more time. Lanes with fast-moving traffic get a safety buffer instead of being cut off mid-flow. If a lane's been skipped too many cycles, it gets forced priority — no lane waits forever. And if an emergency vehicle shows up, it gets immediate green, overriding everything else. Every single decision comes with a one-line explanation — this isn't a black box, we can show a judge exactly why the signal did what it did."

**[1:35–2:05] Proof it works**

"We didn't just simulate this — we ran it against real aerial footage of an actual 4-way intersection. [Live demo or recorded clip here: show the dashboard switching to real video, a lane going green with a logged reason, and the emergency override interrupting it.] And we benchmark ourselves honestly: the same traffic feed also runs through a simulated fixed-timer baseline, side by side, so we can show a real percentage improvement in wait time — not a claimed one."

**[2:05–2:30] Why this is deployable, not just a demo**

"This runs on cameras that are largely already installed at Nagpur's junctions — no new hardware, no under-road sensors to dig in. It's cheap to retrofit, and it only processes vehicle positions and counts — no face recognition, no plate tracking, no identity data at all."

**[2:30–2:50] Close + roadmap**

"Today this is one intersection with a rule-based engine — deliberately, because it's explainable and it works right now. The next step is training a reinforcement-learning policy on the data this system already logs, to coordinate multiple intersections across the city — the kind of signal-coordination benefit that's been validated in research even down to quantum-annealing approaches to the same optimization problem. We're not asking you to imagine this working. You just watched it work."

---

## Anticipated judge questions — quick answers

- **"What if it misclassifies a vehicle?"** → Signal decisions only use total vehicle count, not the class label — so a car mislabeled as a bus doesn't affect timing, only the optional breakdown display. We verified this on our own footage and documented it as a known limitation with a fine-tuning path.
- **"How do you detect the ambulance?"** → For this prototype, manual trigger (represents a siren/light detector we'd add next) — the override logic itself is fully built and already responds to that signal instantly. Being upfront about this is a strength, not a weakness — it shows we know exactly what's real and what's roadmap.
- **"Does this need a GPU?"** → Runs on GPU in real time; CPU-only is slower but workable for a lower-traffic intersection — no exotic hardware required either way.
- **"What about non-4-way intersections / T-junctions?"** → Same core engine; only the number of lane ROIs changes, which is a config change, not a redesign.
- **"How is this different from a normal adaptive signal system?"** → Most adaptive systems in India are still schedule-based (time-of-day profiles). This reacts to what's happening in the current cycle, explains every decision, and has emergency override and starvation prevention built in from day one.
