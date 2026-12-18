# Can we update the hidden history after the caller hears the first packet?

When the first 16 ticks are due, the renderer has 23 ticks of real PCM and pads the remainder with zeros. At the **second** deadline the whole 39 ticks may be used. The ordinary continuation still consults visual and acoustic keys derived with the first observation. The [offline control](SUPPORT.md) showed better movement if the full recording and decision were supplied at the outset. That earlier computation is unavailable during streaming. Can a second, causal computation correct the missing motion after the sound has actually arrived?

## Paired design

Re-use the two development portraits, seed rule 907117, 24 blocks of the four-utterance track, four steps, untrimmed decoder, 512 × 384 and one warmed graph per branch from the [impulse study](IMPULSE.md). Keep the existing randomized arm order within each block. No predictions, privileged future input, additional speech wait, frozen endpoint output, model training or demo change. Use the ordinary 48-block comparison to the saved control. A separate pilot checks implementation.

| Arm | On the next packet | Cue selected on that packet |
| --- | --- | --- |
| plain | Resume from the saved K/V | Second 16 ticks |
| recount | Resume from the saved K/V | All 32 ticks, counting once |
| renew | Recompute hidden states of all positions | Second 16 ticks |
| combined | Recompute hidden states of all positions | All 32 ticks, counting once |

For a renewal, denoise the native block afresh, using the same random stream and the first confirmed packet plus the new 16 + 7 PCM. Keep the previous emitted packet and both of its latent prefixes exactly fixed at the decoder and feedback boundary. The new call sees the original prefix in the outgoing visual history. The hidden states used to decide *only* the new half are provisional. Prior committed tokens, their samples and emitted image hashes remain protected. A discrepancy is expected between uncommitted internal estimates during denoising and fixed prefix outputs. This could improve transitions or make the join worse. That is the test. No reuse across calls or edits to sent video. Warm all solver levels. Measure from dispatch through readback on each half. Additional verification and scoring occur outside that clock.

Check that recomputing the whole activity counter does not require any unreceived audio at either dispatch. Read the active state on the first half normally. If recount is enabled, use the block's starting counter and its full committed PCM on the rear half. Use the original cursor for rollback. For all paths verify exact saved prefix latent equality and the 32-tick sound buffer, sample cursor and RNG after every block. A repeated, initially identical pair must have the same first rendered half. Time all paths, including both branches of a cue change.

## Selection before results

Choose by the earlier [development rule](VISIBILITY.md). Require both subjects to gain at least 2% inside packets over plain, with no additional deadline misses and both error tails within 115% of plain. Require matched tracking and the same direction of interior improvement in both portraits. Exclude an increase over 200 ms in sustained held eyelids or open lips over silence, or over 3 points in active low-opening rate. The selected arm must beat the worst-subject interior motion gain of an eligible recount-only control to attribute the gain to renewal. If several pass, maximize the smaller gain, then prefer lower max packet p95, then the simpler cue. A cue-only win is a separate diagnostic. No eligibility just because the render is slower and denser.

If successful, test the same rule on eight portraits with the original mixed transfer clips. Verify cancellation and a graph with no K/V handoff using identical starts before considering a deployment trial. Include the 95–115% movement target relative to whole at all three horizons, measured active and rest behavior and a new initialization. Assess actual motion at the join and compare real-time delivery in a separate clock. In the absence of a passing candidate leave the four-step split unchanged and publish the negative finding. These tests cannot certify acting or preference.
