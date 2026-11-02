# secrets/

Files here are git-ignored (see `.gitignore` in this folder): they stay on the machine.

| File | What | Where |
|---|---|---|
| `motion_agent.token` | shared secret of the editor (PC) and `g1/g1_agent.py` (robot); one line, at least 32 characters, `chmod 600` | the **same file** in this folder on the PC and in the deployed folder on the robot |

Create it once on the robot, then copy it to the PC:
```
cd ~/Workspace/prashant/g1_stack/apps/g1-motion-studio          # on the robot
python3 -c 'import secrets; print(secrets.token_hex(32))' > secrets/motion_agent.token
chmod 600 secrets/motion_agent.token
```
`MOTION_STUDIO_AGENT_TOKEN_FILE` points the editor and the agent at another file instead.
