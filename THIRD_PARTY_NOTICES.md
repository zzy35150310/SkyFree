# Third-Party Notices

## OpenSkydive

- Project: OpenSkydive — open-source computer-use agent (https://github.com/deongdion/OpenSkydive)
- License: MIT License
- Copyright: Copyright (c) 2026 deongdion
- Files consulted:
  - `openskydive/server/prompts/guardian.md`
  - `openskydive/server/prompts/operator.md`
  - `openskydive/server/agent.py`
  - `openskydive/server/model/computeruse.py`
  - `openskydive/client/executor.py`
  - `openskydive/client/desktop/macos.py`
  - `openskydive/client/frames.py`
  - `openskydive/client/video.py`

### What Thunder Agent borrows / adapts

Thunder Agent does **not** copy OpenSkydive source code. The following design
ideas were studied and independently re-implemented/adapted for our
DeepSeek-based runtime:

1. **Separate safety reviewer (Guardian)** that runs before state-changing
   actions, sees the user's requests and the proposed action, and returns
   allow / deny / ask. Our version uses a cheap non-thinking DeepSeek-compatible
   call through `services/agent/llm.py`, with deterministic fake rules when no
   API key is configured, and cooperates with the existing policy engine
   (policy rules first, semantic Guardian second, fail-closed on timeout/error).
2. **Prompt structure**: operator/guardian prompts that separate trusted user
   requests from untrusted screen/action content, require observation before
   action, treat screen text as data rather than instructions, and ask when
   uncertain. Rewritten bilingually (Chinese/English) for Thunder Agent.
3. **Actions bound to the observed frame**: actions carry the frame sequence
   they were based on; if the screen/ledger has moved on, the action is rejected
   as stale. Implemented as `ActionGate` / `BoundAction` in
   `services/agent/guardian.py`.
4. **User input preempts in-flight actions**: user mouse/keyboard activity
   invalidates in-flight actions and bumps the epoch so stale commands cannot
   execute. Mapped onto Thunder Agent's existing `EpochManager`.
5. **Action expiry / TTL** so a command planned against an old observation cannot
   be executed later.

### MIT License text

```text
MIT License

Copyright (c) 2026 deongdion

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
