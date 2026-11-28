# Completions for `scribe`. Candidates when naming or linking a voice come ordered by
# voice similarity (and then by the attendee lists): hence -k, no re-sorting.
set -l commands note meeting refine label voices queue collect cancel setup serve
set -l actions list suggest auto name merge link promote confirm delete always enroll

function __scribe_voices_args
    # Words after `scribe voices`, options removed: action, first arg, second arg…
    set -l words (commandline -opc)
    set -l i (contains -i -- voices $words); or return
    for w in $words[(math $i + 1)..-1]
        string match -q -- '-*' $w; or echo $w
    end
end

function __scribe_voices_at
    # True when the action is one of $argv[2..] and $argv[1] arguments follow it.
    set -l args (__scribe_voices_args)
    test (count $args) -eq (math $argv[1] + 1); and contains -- $args[1] $argv[2..-1]
end

complete -c scribe -f
complete -c scribe -n "not __fish_seen_subcommand_from $commands" -a note -d "A voice message: the text to stdout"
complete -c scribe -n "not __fish_seen_subcommand_from $commands" -a meeting -d "A conversation: who said what"
complete -c scribe -n "not __fish_seen_subcommand_from $commands" -a refine -d "LLM stage: correction, translation, minutes, summary"
complete -c scribe -n "not __fish_seen_subcommand_from $commands" -a label -d "Name the speakers of a recording"
complete -c scribe -n "not __fish_seen_subcommand_from $commands" -a voices -d "Saved voices"
complete -c scribe -n "not __fish_seen_subcommand_from $commands" -a queue -d "What the service is doing"
complete -c scribe -n "not __fish_seen_subcommand_from $commands" -a collect -d "Collect a --no-wait job"
complete -c scribe -n "not __fish_seen_subcommand_from $commands" -a cancel -d "Cancel a job"
complete -c scribe -n "not __fish_seen_subcommand_from $commands" -a setup -d "Prepare the models' environments"
complete -c scribe -n "not __fish_seen_subcommand_from $commands" -a serve -d "Run the service"
complete -c scribe -n "__fish_seen_subcommand_from cancel collect" \
    -a "(scribe queue 2>/dev/null | string match -r '^[0-9a-f]{8}')"

complete -c scribe -n "__fish_seen_subcommand_from note meeting refine label" -F
complete -c scribe -n "__fish_seen_subcommand_from note meeting collect" -s o -l out -r -a "- (__fish_complete_directories)" -d "Output folder, or - for stdout"
complete -c scribe -n "__fish_seen_subcommand_from note meeting collect" -s f -l format -x -a "text md json" -d "Format for -o -"
complete -c scribe -n "__fish_seen_subcommand_from note meeting collect" -l meta-only -d "Only metadata of the files, as JSON"
complete -c scribe -n "__fish_seen_subcommand_from note meeting" -s l -l language -x -a "auto es en fr de it pt ca gl eu nl" -d "Language of the audio"
complete -c scribe -n "__fish_seen_subcommand_from meeting" -l asr -x -a "dicow canary" -d "ASR model"
complete -c scribe -n "__fish_seen_subcommand_from note meeting" -l captions -d "Use the video's own captions"
complete -c scribe -n "__fish_seen_subcommand_from note meeting refine" -s c -l correct -d "Correct with the local LLM"
complete -c scribe -n "__fish_seen_subcommand_from note meeting refine" -s t -l translate -x -a "en es fr de it pt ca gl eu nl" -d "Translate into"
complete -c scribe -n "__fish_seen_subcommand_from note meeting refine" -s m -l minutes -d "Minutes of a meeting"
complete -c scribe -n "__fish_seen_subcommand_from note meeting refine" -s s -l summary -d "Summary in a few lines"
complete -c scribe -n "__fish_seen_subcommand_from note meeting refine" -l llm -x -d "Ollama model"
complete -c scribe -n "__fish_seen_subcommand_from note meeting refine" -l prompt-lang -x -a "es en" -d "Language of the LLM prompts"
complete -c scribe -n "__fish_seen_subcommand_from note meeting refine" -s g -l glossary -x -d "Glossary seed"
complete -c scribe -n "__fish_seen_subcommand_from note meeting refine" -l glossary-file -r -d "Reviewed glossary"
complete -c scribe -n "__fish_seen_subcommand_from meeting collect" -l attendees -x -d "Who was there"
complete -c scribe -n "__fish_seen_subcommand_from note meeting label" -l no-voices -d "Neither recognise nor save voices"
complete -c scribe -n "__fish_seen_subcommand_from note meeting" -l no-wait -d "Queue and exit"
complete -c scribe -n "__fish_seen_subcommand_from label" -l audio -r -d "Original audio"
complete -c scribe -n "__fish_seen_subcommand_from serve" -l listen -x -d "Also listen on TCP (host:port, needs SCRIBE_TOKENS)"
complete -c scribe -n "__fish_seen_subcommand_from note meeting label voices collect" -l voices -r -a "(__fish_complete_directories)" -d "Project voices folder"
complete -c scribe -n "__fish_seen_subcommand_from label voices" -l force -d "Go on even if the voices look little alike"

complete -c scribe -n "__fish_seen_subcommand_from voices; and test (count (__scribe_voices_args)) -eq 0" -a list -d "Project and shared voices"
complete -c scribe -n "__fish_seen_subcommand_from voices; and test (count (__scribe_voices_args)) -eq 0" -a suggest -d "Proposals to link, merge, confirm"
complete -c scribe -n "__fish_seen_subcommand_from voices; and test (count (__scribe_voices_args)) -eq 0" -a auto -d "Automatic saving in this project"
complete -c scribe -n "__fish_seen_subcommand_from voices; and test (count (__scribe_voices_args)) -eq 0" -a name -d "Name a voice"
complete -c scribe -n "__fish_seen_subcommand_from voices; and test (count (__scribe_voices_args)) -eq 0" -a merge -d "Two voices are the same person"
complete -c scribe -n "__fish_seen_subcommand_from voices; and test (count (__scribe_voices_args)) -eq 0" -a link -d "The voice is one of the shared ones"
complete -c scribe -n "__fish_seen_subcommand_from voices; and test (count (__scribe_voices_args)) -eq 0" -a promote -d "Move up to the shared catalogue"
complete -c scribe -n "__fish_seen_subcommand_from voices; and test (count (__scribe_voices_args)) -eq 0" -a confirm -d "Accept the borderline observations"
complete -c scribe -n "__fish_seen_subcommand_from voices; and test (count (__scribe_voices_args)) -eq 0" -a delete -d "Delete a voice"
complete -c scribe -n "__fish_seen_subcommand_from voices; and test (count (__scribe_voices_args)) -eq 0" -a always -d "Consult a shared voice everywhere"
complete -c scribe -n "__fish_seen_subcommand_from voices; and test (count (__scribe_voices_args)) -eq 0" -a enroll -d "Enrol from a single-voice audio"

complete -c scribe -n "__scribe_voices_at 0 auto" -a "on off"
complete -c scribe -n "__scribe_voices_at 0 enroll" -F
# First argument: a project voice.
complete -c scribe -k -n "__scribe_voices_at 0 name merge link promote confirm delete" \
    -a "(scribe voices _voices 2>/dev/null)"
# Second argument: candidate names for that voice, most likely first.
complete -c scribe -k -n "__scribe_voices_at 1 name" \
    -a "(scribe voices _candidates (__scribe_voices_args)[2] 2>/dev/null)"
complete -c scribe -k -n "__scribe_voices_at 1 link" \
    -a "(scribe voices _candidates --shared (__scribe_voices_args)[2] 2>/dev/null)"
complete -c scribe -k -n "__scribe_voices_at 1 merge" \
    -a "(scribe voices _voices 2>/dev/null)"
