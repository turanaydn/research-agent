# Record with: vhs docs/demo.tape   (https://github.com/charmbracelet/vhs)
# Produces docs/demo.gif. Requires a configured .env.
Output docs/demo.gif

Set Shell "bash"
Set FontSize 16
Set Width 1200
Set Height 700
Set Padding 20
Set TypingSpeed 60ms

Type "research-agent 'recent advances in solar cell efficiency' --depth 3 --max-sources 6 --lang en"
Sleep 500ms
Enter
Sleep 90s
