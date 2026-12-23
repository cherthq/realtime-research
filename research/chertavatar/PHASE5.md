# Can we fix early mouth motion by editing only the silent frames?

**No, under the motion and timing limits we tested.** On 480 offline speech
starts, 383 triggered an early lip event. Even allowing an editor to see the
future, at least 351 of those starts cannot be repaired this way. Halving the
flags while keeping timely articulation would require at most 191.

## What counted as early

We paired 20 previously unused synthetic portraits with 20 distinct audiobook
readers. Each pair supplied two preceding histories, two speech excerpts and
six onset offsets (0, 6, 7, 16, 22 and 23 ticks after tick 32). The 24 starts
per pair share inputs. Treat the 20 pairs as the independent units.

The four-step BF16 AvatarForever research renderer ran at 512 × 384 on one H100.
Each source tick lasts 40 ms. For each 96-tick speech trace we also rendered a
quiet continuation with identical history and random draws. At display position
`j` we used source tick `j - int((j + 153) % 25 == 24)` to reflect the 24 FPS
hold. Starting at position 16, we looked for four consecutive positions where
the inner lip gap differed from the quiet run by more than 0.02 mouth widths.

The first position of that run defines the event. It can precede the scheduled
audio sample even if the run ends after sound begins. Either opening or closing
can trigger it. Some anticipation is natural. We measured neither human preference
nor the first audible phoneme.

## Two checks that can rule out a correction

Freeze the spoken suffix and keep the largest allowed step equal to the largest
source-to-source change in aperture through sound entry. For a previously early
event, require a new run starting between the scheduled onset and 80 ms later.

1. **Missing window.** If none of those three starts has a four-position run,
   no edit confined to earlier frames can create one. This rules out 37 starts.
2. **Motion conflict.** If the first three positions from onset already differ,
   the last silent aperture must lie within 0.02 of its quiet value. Otherwise
   a four-position run begins early. If the fixed first spoken aperture lies
   farther than one allowed step from that interval, the join is impossible.
   This rules out 323 starts.

Nine starts fail both checks, giving 323 + 37 − 9 = 351. The bound exceeds half
the early count for each of the 20 pairs. A case that passes both checks may
still fail elsewhere. Dropping articulation altogether would violate the goal.

[Check implementation](onset_check.py) · [Counts by pair](evidence/phase5/onsets.csv)

Run `python -m unittest -v test_onset_check` in this directory with Python 3.11.
This checks synthetic edge cases and the summary arithmetic. The private tracks,
recordings and renderer runs are excluded. To test new tracks use
`check(speech, quiet, onset, display, scan_from=16)` with aligned aperture values.

## What we tried next

* In a separate development test, blending the first four spoken pictures cut
  early detections from 16 to 1. The largest step across the transition rose
  from 0.2128 to 0.3130 mouth widths. The jump moved into speech.
* After shortening silent audio preview by 80 ms, restoring only the acoustic
  latent changed zero of 16 immediate continuations. Full hidden-state replay
  recovered all 16 reference suffixes but the worst lip step at the visible
  join rose from 0.0196 to 0.0606. All 16 serial replays exceeded 640 ms.
* Across six half-hour pairs, exposure correction reduced frames below half
  their opening brightness from 9,604 to 33. Frames above 125% increased from
  1,397 to 2,091, and one face developed a green cast.

Keep the reference unchanged. Evaluate future corrections across the full
transition, including the last picture already shown, the first syllable,
head and shoulder motion, and the time needed to produce the next packet.
These are offline observations. Phone latency remains unmeasured here.
