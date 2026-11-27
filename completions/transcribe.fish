# Completions for `transcribe`. Candidates when naming or linking a voice come ordered by
# voice similarity (and then by the attendee lists): hence -k, no re-sorting.
set -l commands run correct name voices queue cancel serve
set -l actions list suggest auto name merge link promote confirm delete always enroll

function __transcribe_voices_args
    # Words after `transcribe voices`, options removed: action, first arg, second arg…
    set -l words (commandline -opc)
    set -l i (contains -i -- voices $words); or return
    for w in $words[(math $i + 1)..-1]
        string match -q -- '-*' $w; or echo $w
    end
end

function __transcribe_voices_at
    # True when the action is one of $argv[2..] and $argv[1] arguments follow it.
    set -l args (__transcribe_voices_args)
    test (count $args) -eq (math $argv[1] + 1); and contains -- $args[1] $argv[2..-1]
end

complete -c transcribe -f
complete -c transcribe -n "not __fish_seen_subcommand_from $commands" -a run -d "Transcribe audio files"
complete -c transcribe -n "not __fish_seen_subcommand_from $commands" -a correct -d "LLM stage: correction and minutes"
complete -c transcribe -n "not __fish_seen_subcommand_from $commands" -a name -d "Name the speakers of a recording"
complete -c transcribe -n "not __fish_seen_subcommand_from $commands" -a voices -d "Saved voices"
complete -c transcribe -n "not __fish_seen_subcommand_from $commands" -a queue -d "What the service is doing"
complete -c transcribe -n "not __fish_seen_subcommand_from $commands" -a cancel -d "Cancel a job"
complete -c transcribe -n "not __fish_seen_subcommand_from $commands" -a serve -d "Run the service"
complete -c transcribe -n "__fish_seen_subcommand_from cancel" \
    -a "(transcribe queue 2>/dev/null | string match -r '^[0-9a-f]{8}')"

complete -c transcribe -n "__fish_seen_subcommand_from run correct name" -F
complete -c transcribe -n "__fish_seen_subcommand_from run" -l out -r -a "(__fish_complete_directories)" -d "Output folder"
complete -c transcribe -n "__fish_seen_subcommand_from run" -l profile -x -a "meeting note" -d "Kind of audio"
complete -c transcribe -n "__fish_seen_subcommand_from run" -l asr -x -a "dicow canary" -d "ASR model"
complete -c transcribe -n "__fish_seen_subcommand_from run" -l language -x -d "Language of the audio"
complete -c transcribe -n "__fish_seen_subcommand_from run" -l correct -d "Correct with the local LLM"
complete -c transcribe -n "__fish_seen_subcommand_from run correct" -l minutes -d "Write the minutes"
complete -c transcribe -n "__fish_seen_subcommand_from correct" -l only-minutes -d "Only the minutes"
complete -c transcribe -n "__fish_seen_subcommand_from correct" -l no-correct -d "Reuse the earlier correction"
complete -c transcribe -n "__fish_seen_subcommand_from run correct" -l translate -x -a "en es fr de it pt ca gl eu nl" -d "Also translate into"
complete -c transcribe -n "__fish_seen_subcommand_from run correct" -l prompt-lang -x -a "es en" -d "Language of the LLM prompts"
complete -c transcribe -n "__fish_seen_subcommand_from run correct" -l glossary -x -d "Glossary seed"
complete -c transcribe -n "__fish_seen_subcommand_from run correct" -l glossary-file -r -d "Reviewed glossary"
complete -c transcribe -n "__fish_seen_subcommand_from run" -l attendees -x -d "Who was there"
complete -c transcribe -n "__fish_seen_subcommand_from run" -l no-voices -d "Neither recognise nor save voices"
complete -c transcribe -n "__fish_seen_subcommand_from run" -l json -d "Only metadata, as JSON"
complete -c transcribe -n "__fish_seen_subcommand_from run" -l no-wait -d "Queue and exit"
complete -c transcribe -n "__fish_seen_subcommand_from run" -l collect -x -d "Collect a --no-wait job"
complete -c transcribe -n "__fish_seen_subcommand_from run name" -l no-save -d "Leave nothing saved"
complete -c transcribe -n "__fish_seen_subcommand_from run name voices" -l voices -r -a "(__fish_complete_directories)" -d "Project voices folder"
complete -c transcribe -n "__fish_seen_subcommand_from name voices" -l force -d "Go on even if the voices look little alike"

complete -c transcribe -n "__fish_seen_subcommand_from voices; and test (count (__transcribe_voices_args)) -eq 0" -a list -d "Project and shared voices"
complete -c transcribe -n "__fish_seen_subcommand_from voices; and test (count (__transcribe_voices_args)) -eq 0" -a suggest -d "Proposals to link, merge, confirm"
complete -c transcribe -n "__fish_seen_subcommand_from voices; and test (count (__transcribe_voices_args)) -eq 0" -a auto -d "Automatic saving in this project"
complete -c transcribe -n "__fish_seen_subcommand_from voices; and test (count (__transcribe_voices_args)) -eq 0" -a name -d "Name a voice"
complete -c transcribe -n "__fish_seen_subcommand_from voices; and test (count (__transcribe_voices_args)) -eq 0" -a merge -d "Two voices are the same person"
complete -c transcribe -n "__fish_seen_subcommand_from voices; and test (count (__transcribe_voices_args)) -eq 0" -a link -d "The voice is one of the shared ones"
complete -c transcribe -n "__fish_seen_subcommand_from voices; and test (count (__transcribe_voices_args)) -eq 0" -a promote -d "Move up to the shared catalogue"
complete -c transcribe -n "__fish_seen_subcommand_from voices; and test (count (__transcribe_voices_args)) -eq 0" -a confirm -d "Accept the borderline observations"
complete -c transcribe -n "__fish_seen_subcommand_from voices; and test (count (__transcribe_voices_args)) -eq 0" -a delete -d "Delete a voice"
complete -c transcribe -n "__fish_seen_subcommand_from voices; and test (count (__transcribe_voices_args)) -eq 0" -a always -d "Consult a shared voice everywhere"
complete -c transcribe -n "__fish_seen_subcommand_from voices; and test (count (__transcribe_voices_args)) -eq 0" -a enroll -d "Enrol from a single-voice audio"

complete -c transcribe -n "__transcribe_voices_at 0 auto" -a "on off"
complete -c transcribe -n "__transcribe_voices_at 0 enroll" -F
# First argument: a project voice.
complete -c transcribe -k -n "__transcribe_voices_at 0 name merge link promote confirm delete" \
    -a "(transcribe voices _voices 2>/dev/null)"
# Second argument: candidate names for that voice, most likely first.
complete -c transcribe -k -n "__transcribe_voices_at 1 name" \
    -a "(transcribe voices _candidates (__transcribe_voices_args)[2] 2>/dev/null)"
complete -c transcribe -k -n "__transcribe_voices_at 1 link" \
    -a "(transcribe voices _candidates --shared (__transcribe_voices_args)[2] 2>/dev/null)"
complete -c transcribe -k -n "__transcribe_voices_at 1 merge" \
    -a "(transcribe voices _voices 2>/dev/null)"
