# H3 Storyboard Skill — Key Knowledge (from phileiny/h3-storyboard-skill)

## Source
- GitHub: https://github.com/phileiny/h3-storyboard-skill
- 752 lines of verified H3 performance knowledge
- All rules empirically tested with PSNR measurements

## Core Rules (VERIFIED)

### 1. One Shot = One Emotion
- >2-3 expression beats per shot → model averages them out (frozen face)
- PSNR 42 dB = frozen frame, 22 dB = good performance, 19 dB = excellent
- Solution: 2-3 second shots, one main beat each

### 2. Dialogue `<d>` Tag Steals Time
- H3 reallocates frames to shots with dialogue
- Shot with dialogue: 55→84 frames (more time for face)
- Adjacent shots: 56→42 frames (less time, background degrades)
- Rule: Put dialogue in its own shot, don't mix with action beats

### 3. What H3 CANNOT Do
- Contact-driven causality (hand knocking cup → cup falls by itself)
- Liquid volume conservation (coffee overflows, spreads forever)
- "Nothing changes" instruction (bleeds into whole shot)
- Solution: Don't film the collision — film the aftermath

### 4. Lip Sync Rules
- Mouth moves for ENTIRE shot duration if dialogue present
- Doesn't stop at next beat marker
- H3 starts mouth movement 1.2s before actual speech
- For voiceover (VO): lips stay closed, `<d>[Language] text</d>`

### 5. Camera Before Face
- If character looks at something off-frame → they look at camera (staged look)
- Fix: move camera to where character is already looking
- Tested 3 times: adding head turn failed, moving camera worked

### 6. Silent Characters
- Facial expressions work but are risky
- Large body movements are reliable: shoulder drop, hand wipe, head retreat
- Locomotion (sitting up, standing, walking) almost never fails

### 7. Design Changes Hidden in Eye Close
- Close eyes → change reference image → open eyes = new design
- No cut needed for character redesign mid-shot

## Measurement Method
- PSNR between consecutive frames
- Lower PSNR = more movement = better performance
- 42 dB = frozen, 30 dB = subtle, 22 dB = good, 19 dB = excellent

## Application to WuBu Cohost
- Use for: scripted dialogue scenes, emotional performances
- Avoid: collision shots, liquid effects, multi-beat shots
- Structure: 2-3s shots, one emotion each, dialogue in own shot
- Audio: H3 native for sync, VO for flexibility
