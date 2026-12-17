# submission.zip

`submission.zip` (the packaged model, data card and runner, ~760 MB) is stored here as 90 MB parts because
GitHub rejects files over 100 MB. Rebuild and check it from the repository root:

    cat submission.zip.part-* > submission.zip
    unzip submission.zip
    python -m scripts.evaluate --submission submission/
