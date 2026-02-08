# Lessons Learned

## UI/Styling

### Don't fight Streamlit defaults
- Streamlit uses BaseWeb components with complex nested selectors
- Trying to override every default leads to inconsistent results
- Better approach: minimal CSS, use native Streamlit components where possible
- Only override what's truly necessary

### Verify readability before committing
- Always check: light background (#ffffff) + dark text (#1a1a1a)
- Minimum contrast ratio: 4.5:1 for WCAG AA compliance
- Test hover states - Streamlit has red hovers by default that need overriding
- Ask: "Can I read this without straining?"

### Read requirements carefully
- "no color filled boxes" != "color filled boxes"
- When in doubt, clarify before implementing
- Misreading costs more time than asking

### Start simple, add complexity only if needed
- First attempt had 150+ lines of CSS fighting defaults
- Final working version: ~60 lines of essential overrides
- Complex solutions often indicate wrong approach

## Process

### Use plan mode for UI refactors
- UI work involves many interconnected decisions
- Should have planned: color palette, component styles, typography upfront
- Would have caught the "no color boxes" requirement earlier

### Test in browser immediately
- Don't stack multiple CSS changes without verifying
- Each change should be tested before moving on
- Easier to isolate issues with incremental changes
