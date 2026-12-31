#include "Analysis.h"

static const juce::uint32 palette[] = { 0xff22e5ff, 0xffff3b3b, 0xffff9f1c, 0xfff5e21a,
                                        0xff1ee87a, 0xff1f7bff, 0xff8a4bff, 0xffff3fc0 };

struct Clonify : juce::AudioProcessor, juce::Thread
{
    Clonify() : AudioProcessor (BusesProperties().withInput ("In", juce::AudioChannelSet::stereo())
                                                 .withOutput ("Out", juce::AudioChannelSet::stereo())),
                Thread ("analysis") {}
    ~Clonify() override { stopThread (4000); }

    // shared state
    juce::SpinLock lock;
    Profile reference;                 // guarded by lock
    Analyzer input;                    // guarded by lock
    juce::String songName;             // guarded by lock
    std::atomic<bool> hasRef { false }, loading { false }, failed { false };
    std::atomic<float> progress { 0 }, amount { 1.0f };
    std::atomic<float> threshold { 0 }, ratio { 1 }, makeup { 0 }, widthGain { 1 };
    std::array<std::atomic<float>, 1024> scope {};
    std::atomic<int> scopePos { 0 };

    std::atomic<float> gateDb { -45.0f }, outDb { 0.0f };
    std::atomic<float> lowDb { 0 }, midDb { 0 }, highDb { 0 }, deess { 50 }, deessHz { 5500 };
    std::atomic<int> theme { 0 };
    juce::dsp::LinkwitzRileyFilter<float> split;
    float hiEnv = 0, fullEnv = 0;
    juce::dsp::NoiseGate<float> gate;
    juce::dsp::Convolution eq;
    juce::dsp::Compressor<float> comp;
    juce::SmoothedValue<float> gain, side;
    juce::File file;
    double rate = 44100;

    void load (const juce::File& f)
    {
        if (loading) return;
        stopThread (4000);
        file = f; progress = 0; failed = false; loading = true;
        startThread();
    }

    void run() override
    {
        juce::AudioFormatManager formats;
        formats.registerBasicFormats();
        std::unique_ptr<juce::AudioFormatReader> reader (formats.createReaderFor (file));
        if (reader == nullptr || reader->lengthInSamples <= 0) { failed = true; loading = false; return; }

        auto a = std::make_unique<Analyzer>();
        a->reset (reader->sampleRate);
        juce::AudioBuffer<float> block (2, 32768);
        for (juce::int64 p = 0; p < reader->lengthInSamples && ! threadShouldExit(); p += 32768)
        {
            const int n = (int) juce::jmin ((juce::int64) 32768, reader->lengthInSamples - p);
            reader->read (&block, 0, n, p, true, true);
            for (int i = 0; i < n; ++i)
                a->push (block.getSample (0, i), block.getSample (reader->numChannels > 1 ? 1 : 0, i));
            progress = (float) (p + n) / (float) reader->lengthInSamples;
        }
        if (a->profile.frames > 0 && ! threadShouldExit())
        {
            const juce::SpinLock::ScopedLockType l (lock);
            reference = a->profile;
            songName = file.getFileNameWithoutExtension();
            input.reset (rate);        // relearn your track for the new song
            hasRef = true;
        }
        else failed = true;
        loading = false;
    }

    // Builds the "preset" from reference vs. your track. Called on the message thread.
    void match()
    {
        Profile ref, in;
        {
            const juce::SpinLock::ScopedLockType l (lock);
            ref = reference; in = input.profile;
        }
        std::array<float, numBands> curve {};
        const bool ready = hasRef && in.frames >= 10;
        if (ready)
        {
            float mean = 0;
            for (int b = 0; b < numBands; ++b) { curve[(size_t) b] = ref.bandDb (b) - in.bandDb (b); }
            int used = 0;
            for (int b = 0; b < numBands; ++b)
                if (Profile::bandFreq (b) > 100.0f && Profile::bandFreq (b) < 8000.0f) { mean += curve[(size_t) b]; ++used; }
            mean /= (float) used;
            for (auto& c : curve) c = juce::jlimit (-18.0f, 18.0f, c - mean) * amount.load();

            const float extra = juce::jmax (0.0f, in.crestDb() - ref.crestDb()) * amount.load();
            ratio = juce::jlimit (1.0f, 6.0f, 1.0f + extra * 0.5f);
            threshold = juce::jlimit (-60.0f, 0.0f, in.rmsDb() + 3.0f);
            makeup = juce::jlimit (-18.0f, 18.0f, ref.rmsDb() - in.rmsDb()) * amount.load();
            const float w = juce::jlimit (0.0f, 2.5f, ref.width() / (in.width() + 1e-4f));
            widthGain = 1.0f + (w - 1.0f) * amount.load();
        }
        else { ratio = 1; threshold = 0; makeup = 0; widthGain = 1; }
        for (int b = 0; b < numBands; ++b)   // your side-panel tweaks on top of the match
        {
            const float oct = std::log2 (Profile::bandFreq (b));
            const float lo = juce::jlimit (0.0f, 1.0f, std::log2 (350.0f) - oct);
            const float hi = juce::jlimit (0.0f, 1.0f, oct - std::log2 (2500.0f));
            curve[(size_t) b] += lo * lowDb + hi * highDb + (1.0f - lo - hi) * midDb;
        }
        makeFilter (curve);
    }

    void makeFilter (const std::array<float, numBands>& curve)
    {
        constexpr int n = 2048;
        juce::dsp::FFT fft (11);
        std::vector<float> d ((size_t) n * 2, 0.0f);
        for (int i = 0; i <= n / 2; ++i)
        {
            const float f = juce::jmax (30.0f, (float) (i * rate / n));
            const float x = juce::jlimit (0.0f, float (numBands - 1), std::log (f / 30.0f) / std::log (600.0f) * (numBands - 1));
            const int b = juce::jmin (numBands - 2, (int) x);
            const float db = curve[(size_t) b] + (x - b) * (curve[(size_t) b + 1] - curve[(size_t) b]);
            d[(size_t) i * 2] = juce::Decibels::decibelsToGain (db);
        }
        fft.performRealOnlyInverseTransform (d.data());
        juce::AudioBuffer<float> ir (1, n);
        for (int i = 0; i < n; ++i)
        {
            const float hann = 0.5f - 0.5f * std::cos (juce::MathConstants<float>::twoPi * i / n);
            ir.setSample (0, i, d[(size_t) ((i + n / 2) % n)] * hann);
        }
        using C = juce::dsp::Convolution;
        eq.loadImpulseResponse (std::move (ir), rate, C::Stereo::no, C::Trim::no, C::Normalise::no);
    }

    void prepareToPlay (double sr, int blockSize) override
    {
        rate = sr;
        juce::dsp::ProcessSpec spec { sr, (juce::uint32) blockSize, 2 };
        eq.prepare (spec); comp.prepare (spec); gate.prepare (spec); split.prepare (spec); hiEnv = fullEnv = 0;
        gate.setRatio (10.0f); gate.setAttack (2.0f); gate.setRelease (120.0f);
        comp.setAttack (15.0f); comp.setRelease (150.0f);
        gain.reset (sr, 0.2); side.reset (sr, 0.2);
        gain.setCurrentAndTargetValue (1); side.setCurrentAndTargetValue (1);
        { const juce::SpinLock::ScopedLockType l (lock); input.reset (sr); }
        setLatencySamples (1024);
        match();
    }
    void releaseResources() override {}

    bool isBusesLayoutSupported (const BusesLayout& b) const override
    {
        return b.getMainInputChannelSet() == juce::AudioChannelSet::stereo()
            && b.getMainOutputChannelSet() == juce::AudioChannelSet::stereo();
    }

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        auto* L = buffer.getWritePointer (0);
        auto* R = buffer.getWritePointer (1);
        const int n = buffer.getNumSamples();
        {
            const juce::SpinLock::ScopedTryLockType l (lock);
            if (l.isLocked() && hasRef)   // learn about 20 seconds of your audio, then hold
                for (int i = 0; i < n && input.profile.frames < (int) (20 * rate / fftSize); ++i)
                    input.push (L[i], R[i]);
        }
        juce::dsp::AudioBlock<float> block (buffer);
        juce::dsp::ProcessContextReplacing<float> context (block);
        gate.setThreshold (gateDb); gate.process (context);   // cut noise before anything boosts it
        eq.process (context);
        comp.setThreshold (threshold); comp.setRatio (ratio);
        comp.process (context);

        // de-esser: turn down only the top band, only while an S is sticking out
        split.setCutoffFrequency (deessHz);
        const float strength = deess / 100.0f;
        const float attack = (float) std::exp (-1.0 / (0.001 * rate)), release = (float) std::exp (-1.0 / (0.060 * rate));
        auto follow = [=] (float& env, float x) { const float c = x > env ? attack : release; env = c * env + (1.0f - c) * x; };
        for (int i = 0; i < n; ++i)
        {
            float loL, hiL, loR, hiR;
            split.processSample (0, L[i], loL, hiL);
            split.processSample (1, R[i], loR, hiR);
            follow (hiEnv, juce::jmax (std::abs (hiL), std::abs (hiR)));
            follow (fullEnv, juce::jmax (std::abs (L[i]), std::abs (R[i])));
            const float over = juce::Decibels::gainToDecibels (hiEnv) - juce::Decibels::gainToDecibels (fullEnv)
                               + 4.0f + 12.0f * strength;
            const float cut = hiEnv > 0.003f ? juce::jlimit (0.0f, 18.0f * strength, over * 1.5f) : 0.0f;
            const float k = juce::Decibels::decibelsToGain (-cut);
            L[i] = loL + hiL * k; R[i] = loR + hiR * k;
        }

        gain.setTargetValue (juce::Decibels::decibelsToGain (juce::jmin (makeup.load(), 6.0f) + outDb.load()));
        side.setTargetValue (widthGain);
        auto clip = [] (float x) { const float a = std::abs (x);
            return a < 0.9f ? x : std::copysign (0.9f + 0.1f * std::tanh ((a - 0.9f) * 10.0f), x); };
        int p = scopePos;
        for (int i = 0; i < n; ++i)
        {
            const float g = gain.getNextValue(), m = 0.5f * (L[i] + R[i]), s = 0.5f * (L[i] - R[i]) * side.getNextValue();
            L[i] = clip ((m + s) * g); R[i] = clip ((m - s) * g);
            if ((i & 3) == 0) { scope[(size_t) p] = 0.5f * (L[i] + R[i]); p = (p + 1) % 1024; }
        }
        scopePos = p;
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "Clonify"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.05; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    // Saved inside your FL project (and FL's own preset menu)
    void getStateInformation (juce::MemoryBlock& out) override
    {
        juce::MemoryOutputStream s (out, false);
        const juce::SpinLock::ScopedLockType l (lock);
        s.writeBool (hasRef); s.writeFloat (amount); s.writeString (songName);
        s.write (&reference, sizeof (Profile));
        s.write (&input.profile, sizeof (Profile));
        s.writeFloat (gateDb); s.writeFloat (outDb);
        for (auto* v : { &lowDb, &midDb, &highDb, &deess, &deessHz }) s.writeFloat (*v);
        s.writeInt (theme);
    }
    void setStateInformation (const void* data, int size) override
    {
        juce::MemoryInputStream s (data, (size_t) size, false);
        if ((size_t) size < 2 * sizeof (Profile)) return;
        {
            const juce::SpinLock::ScopedLockType l (lock);
            hasRef = s.readBool(); amount = s.readFloat(); songName = s.readString();
            s.read (&reference, sizeof (Profile));
            s.read (&input.profile, sizeof (Profile));
            if (! s.isExhausted()) { gateDb = s.readFloat(); outDb = s.readFloat(); }
            for (auto* v : { &lowDb, &midDb, &highDb, &deess, &deessHz }) if (! s.isExhausted()) *v = s.readFloat();
            if (! s.isExhausted()) theme = juce::jlimit (0, 7, s.readInt());
        }
        match();
    }
};

struct Look : juce::LookAndFeel_V4
{
    juce::Colour c;
    void drawLinearSlider (juce::Graphics& g, int x, int y, int w, int h, float pos, float, float,
                           const juce::Slider::SliderStyle, juce::Slider&) override
    {
        const float cy = y + h * 0.5f;
        g.setColour (juce::Colour (0xff25282c)); g.fillRoundedRectangle ((float) x, cy - 2, (float) w, 4, 2);
        g.setColour (c); g.fillRoundedRectangle ((float) x, cy - 2, pos - x, 4, 2);
        g.setColour (c.withAlpha (0.25f)); g.fillEllipse (pos - 13, cy - 13, 26, 26);
        g.setColour (c); g.fillEllipse (pos - 9, cy - 9, 18, 18);
    }
    void drawButtonBackground (juce::Graphics& g, juce::Button& b, const juce::Colour& fill, bool over, bool) override
    {
        auto r = b.getLocalBounds().toFloat().reduced (5);
        const bool swatch = b.getButtonText().isEmpty();
        if (swatch) { g.setColour (fill); g.fillRoundedRectangle (r, 7); }
        for (float w : { 9.0f, 5.0f, 1.5f })
        {
            g.setColour (c.withAlpha (w < 2 ? 0.9f : over ? 0.18f : 0.07f));
            if (! swatch || w < 2 || over) g.drawRoundedRectangle (r, swatch ? 7.0f : 12.0f, w);
        }
    }
    void drawButtonText (juce::Graphics& g, juce::TextButton& b, bool, bool) override
    {
        g.setColour (c); g.setFont (juce::FontOptions (22.0f));
        g.drawText (b.getButtonText(), b.getLocalBounds(), juce::Justification::centred);
    }
};

// Everything is laid out on a 1584 x 992 canvas, then scaled to fit the window
struct Panel : juce::Component, juce::FileDragAndDropTarget, juce::Timer
{
    Clonify& p;
    Look lf;
    juce::Slider sliders[8];
    juce::TextButton swatches[8], choose { "CHOOSE SONG" }, relearn { "RELEARN MY TRACK" }, resetTweaks { "R" };
    std::unique_ptr<juce::FileChooser> chooser;
    juce::dsp::FFT fft { 10 };
    std::array<float, 2048> spectrum {};
    float spin = 0, level = 0; int ticks = 0, lastFrames = -1; float lastAmount = -1; bool hover = false;

    Panel (Clonify& c) : p (c)
    {
        setLookAndFeel (&lf);
        setup (0, p.amount, 0, 1, 0.01);    setup (1, p.lowDb, -12, 12, 0.5);
        setup (2, p.midDb, -12, 12, 0.5);   setup (3, p.highDb, -12, 12, 0.5);
        setup (4, p.deess, 0, 100, 1);      setup (5, p.deessHz, 4000, 9000, 100);
        setup (6, p.gateDb, -80, -20, 1);   setup (7, p.outDb, -24, 6, 0.5);
        for (int i = 0; i < 8; ++i)
        {
            swatches[i].setColour (juce::TextButton::buttonColourId, juce::Colour (palette[i]).darker (0.25f));
            swatches[i].onClick = [this, i] { p.theme = i; lf.c = juce::Colour (palette[i]); repaint(); };
            swatches[i].setBounds (265 + i * 75, 736, 60, 60);
            addAndMakeVisible (swatches[i]);
        }
        choose.setBounds (211, 825, 328, 80); relearn.setBounds (574, 825, 338, 80);
        resetTweaks.setBounds (1475, 45, 56, 56);
        resetTweaks.onClick = [this] {
            const double defaults[] = { 1, 0, 0, 0, 50, 5500, -45, 0 };
            for (int i = 0; i < 8; ++i) sliders[i].setValue (defaults[i]);
        };
        relearn.onClick = [this] { const juce::SpinLock::ScopedLockType l (p.lock); p.input.reset (p.rate); };
        choose.onClick = [this] {
            chooser = std::make_unique<juce::FileChooser> ("Pick a song", juce::File(), "*.wav;*.mp3;*.flac;*.aif;*.aiff;*.ogg");
            chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                [this] (const juce::FileChooser& fc) { if (fc.getResult().existsAsFile()) p.load (fc.getResult()); });
        };
        addAndMakeVisible (choose); addAndMakeVisible (relearn); addAndMakeVisible (resetTweaks);
        lf.c = juce::Colour (palette[p.theme.load()]);
        startTimerHz (30);
    }
    ~Panel() override { setLookAndFeel (nullptr); }

    void setup (int i, std::atomic<float>& v, double min, double max, double step)
    {
        auto& s = sliders[i];
        s.setRange (min, max, step);
        s.setValue (v.load(), juce::dontSendNotification);
        s.setTextBoxStyle (juce::Slider::NoTextBox, false, 0, 0);
        s.onValueChange = [this, i, &v] { v = (float) sliders[i].getValue(); lastAmount = -1; repaint(); };
        s.setBounds (1170, 140 + i * 83, 256, 34);
        addAndMakeVisible (s);
    }

    bool isInterestedInFileDrag (const juce::StringArray&) override { return true; }
    void fileDragEnter (const juce::StringArray&, int, int) override { hover = true; }
    void fileDragExit (const juce::StringArray&) override { hover = false; }
    void filesDropped (const juce::StringArray& f, int, int) override { hover = false; p.load (juce::File (f[0])); }

    void timerCallback() override
    {
        float sum = 0;
        spectrum.fill (0);
        const int start = p.scopePos;
        for (int i = 0; i < 1024; ++i)
        {
            const float v = p.scope[(size_t) ((start + i) % 1024)].load();
            sum += v * v;
            spectrum[(size_t) i] = v * (0.5f - 0.5f * std::cos (i * juce::MathConstants<float>::twoPi / 1024.0f));
        }
        fft.performFrequencyOnlyForwardTransform (spectrum.data());
        level += 0.3f * (juce::jmin (1.0f, std::sqrt (sum / 1024.0f) * 4.0f) - level);
        spin += 0.02f + 0.12f * level;
        if (++ticks % 15 == 0 && ! p.loading)
        {
            int frames;
            { const juce::SpinLock::ScopedLockType l (p.lock); frames = p.input.profile.frames; }
            if (frames != lastFrames || p.amount != lastAmount) { p.match(); lastFrames = frames; lastAmount = p.amount; }
        }
        repaint();
    }

    void box (juce::Graphics& g, juce::Rectangle<float> r, float glow)
    {
        for (float w : { 10.0f, 5.0f, 1.5f })
        {
            g.setColour (lf.c.withAlpha (w < 2 ? glow : glow * 0.1f));
            g.drawRoundedRectangle (r, 14, w);
        }
    }

    void text (juce::Graphics& g, const juce::String& s, float x, float y, float w, float size,
               juce::Justification j = juce::Justification::centred, float alpha = 1.0f)
    {
        g.setColour (lf.c.withAlpha (alpha));
        g.setFont (juce::FontOptions (size));
        g.drawText (s, juce::Rectangle<float> (x, y - size, w, size * 2), j);
    }

    void icon (juce::Graphics& g, int i, float x, float y)
    {
        box (g, { x - 25, y - 26, 50, 52 }, 0.3f);
        juce::Path s;
        if (i == 0) { s.addEllipse (x - 10, y - 10, 20, 20); s.addEllipse (x - 3, y - 3, 6, 6);
                      s.startNewSubPath (x - 15, y); s.lineTo (x - 8, y); s.startNewSubPath (x + 8, y); s.lineTo (x + 15, y);
                      s.startNewSubPath (x, y - 15); s.lineTo (x, y - 8); s.startNewSubPath (x, y + 8); s.lineTo (x, y + 15); }
        else if (i == 1) for (float r : { 6.0f, 12.0f, 18.0f }) s.addCentredArc (x - 9, y, r, r, 0, 0.8f, 2.35f, true);
        else if (i == 3) { text (g, "H", x - 25, y, 50, 26); return; }
        else if (i == 4) { text (g, "S", x - 25, y, 50, 30); return; }
        else if (i == 6) { s.addRectangle (x - 11, y - 11, 22, 22); s.startNewSubPath (x - 7, y + 7); s.lineTo (x + 7, y - 7); }
        else if (i == 7) { s.startNewSubPath (x - 12, y - 5); s.lineTo (x - 6, y - 5); s.lineTo (x + 2, y - 12); s.lineTo (x + 2, y + 12);
                           s.lineTo (x - 6, y + 5); s.lineTo (x - 12, y + 5); s.closeSubPath();
                           s.addCentredArc (x + 2, y, 10, 10, 0, 0.8f, 2.35f, true); }
        else { s.startNewSubPath (x - 15, y); s.lineTo (x - 8, y); s.lineTo (x - 3, y - 12); s.lineTo (x + 3, y + 12);
               s.lineTo (x + 8, y); s.lineTo (x + 15, y); }
        g.setColour (lf.c); g.strokePath (s, juce::PathStrokeType (2.0f));
    }

    void globe (juce::Graphics& g)
    {
        const float cx = 551, cy = 512, R = 162 * (1.0f + 0.08f * level), pi = juce::MathConstants<float>::pi;
        g.setGradientFill (juce::ColourGradient (lf.c.withAlpha (0.16f + 0.3f * level), cx, cy,
                                                 lf.c.withAlpha (0.0f), cx + 260, cy, true));
        g.fillEllipse (cx - 260, cy - 260, 520, 520);
        for (int i = 0; i < 4; ++i)   // orbit rings and floor ripples
        {
            const float w = 190.0f + i * 34, f = 40.0f + i * 38;
            g.setColour (lf.c.withAlpha (0.22f - 0.04f * i));
            g.drawEllipse (cx - w, cy - 50 - i * 6, w * 2, 130 + i * 14.0f, 1.2f);
            g.drawEllipse (cx - f, cy + R - f * 0.16f, f * 2, f * 0.32f, 1.2f);
        }
        for (int i = 0; i < 60; ++i)   // drifting particles
        {
            const float a = i * 2.4f + spin * 0.15f, d = 200.0f + (i * 37) % 180;
            g.setColour (lf.c.withAlpha (0.15f + (i % 5) * 0.12f));
            g.fillEllipse (cx + d * std::cos (a), cy + d * 0.45f * std::sin (a), 3, 3);
        }
        for (int m = 0; m < 14; ++m)   // spinning meridians
        {
            const float w = R * std::abs (std::cos (spin + m * pi / 14));
            g.setColour (lf.c.withAlpha (0.12f));
            g.drawEllipse (cx - w, cy - R, w * 2, R * 2, 1.0f);
        }
        const int start = p.scopePos;
        for (int k = 1; k < 14; ++k)   // glowing rings that ripple with the sound
        {
            const float a = -pi / 2 + k * pi / 14, wave = p.scope[(size_t) ((start + k * 70) % 1024)].load();
            const float w = R * std::cos (a) * (1.0f + 0.12f * wave), h = w * 0.2f, y = cy + R * std::sin (a);
            g.setColour (lf.c.withAlpha (0.14f)); g.drawEllipse (cx - w, y - h, w * 2, h * 2, 6.0f);
            g.setColour (lf.c.withAlpha (0.9f));  g.drawEllipse (cx - w, y - h, w * 2, h * 2, 1.6f);
        }
    }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff010305));
        g.setColour (lf.c);
        g.setFont (juce::Font (juce::FontOptions (66.0f, juce::Font::bold)).withExtraKerningFactor (0.14f));
        g.drawText ("CLONIFY", 77, 25, 946, 80, juce::Justification::centred);

        juce::String name; int frames;
        { const juce::SpinLock::ScopedLockType l (p.lock); name = p.songName; frames = p.input.profile.frames; }
        const int need = (int) (20 * p.rate / fftSize);

        box (g, { 77, 123, 946, 196 }, hover ? 1.0f : 0.75f);
        for (int i = 0; i < 40; ++i)   // little waveforms on both sides
        {
            const float h = 4 + std::abs (std::sin (i * 1.7f) * std::sin (i * 0.23f)) * (40 + 30 * level);
            g.setColour (lf.c.withAlpha (0.18f));
            g.fillRect (95.0f + i * 6, 230 - h, 2.0f, h * 2);
            g.fillRect (1003.0f - i * 6, 230 - h, 2.0f, h * 2);
        }
        juce::Path cloud;
        cloud.startNewSubPath (534, 204); cloud.cubicTo (510, 204, 516, 176, 534, 180);
        cloud.cubicTo (536, 152, 572, 152, 575, 178); cloud.cubicTo (598, 176, 598, 204, 576, 204);
        cloud.startNewSubPath (555, 206); cloud.lineTo (555, 178);
        cloud.startNewSubPath (545, 188); cloud.lineTo (555, 178); cloud.lineTo (565, 188);
        g.setColour (lf.c); g.strokePath (cloud, juce::PathStrokeType (2.5f));

        const juce::String status = p.loading ? "CLONING... " + juce::String ((int) (p.progress * 100)) + "%"
            : p.failed ? "COULD NOT READ THAT FILE"
            : ! p.hasRef ? "DROP A SONG HERE"
            : frames < 10 ? "NOW PRESS PLAY ON YOUR TRACK"
            : frames < need ? "MATCHING " + juce::String (100 * frames / need) + "%" : "CLONED";
        text (g, status, 90, 237, 920, 30);
        text (g, p.hasRef ? name : juce::String ("MP3, WAV, FLAC, AIFF, OGG"), 90, 275, 920, 18, juce::Justification::centred, 0.55f);
        if (p.loading) { g.setColour (lf.c); g.fillRect (251.0f, 298.0f, 600.0f * p.progress, 5.0f); }

        globe (g);

        juce::Path arrow;
        const float ax = 295.0f + p.theme * 75;
        arrow.addTriangle (ax - 9, 715, ax + 9, 715, ax, 727);
        g.setColour (lf.c); g.fillPath (arrow);

        box (g, { 1090, 24, 470, 938 }, 0.2f);
        g.setColour (lf.c.withAlpha (0.7f));
        g.drawLine (1083, 38, 1083, 948, 1.5f); g.fillEllipse (1078, 463, 10, 10);
        text (g, "TWEAK", 1090, 71, 458, 28);

        const char* names[] = { "MATCH", "LOW", "MID", "HIGH", "DE-ESS", "Hz S", "GATE", "VOLUME" };
        for (int i = 0; i < 8; ++i)
        {
            const double v = sliders[i].getValue();
            const juce::String value = i == 0 ? juce::String (juce::roundToInt (v * 100)) + "%"
                : i == 4 ? juce::String ((int) v) + "%" : i == 5 ? juce::String ((int) v)
                : (i == 6 ? juce::String (juce::roundToInt (v)) : juce::String (v, 1)) + " dB";
            const float y = 143.0f + i * 83;
            icon (g, i, 1138, y + 4);
            text (g, i == 5 ? value + " Hz S" : value + " " + names[i], 1179, y - 8, 250, 18, juce::Justification::centredLeft);
            box (g, { 1442, y - 14, 93, 40 }, 0.3f);
            text (g, value, 1442, y + 6, 93, 18);
        }

        box (g, { 1113, 794, 422, 136 }, 0.3f);
        text (g, level > 0.02f ? "ANALYZING FREQUENCIES..." : "WAITING FOR AUDIO", 1131, 823, 300, 16, juce::Justification::centredLeft);
        for (int i = 0; i < 64; ++i)
        {
            const int bin = 1 + (int) std::pow (500.0f, i / 63.0f);
            const int dots = juce::jlimit (1, 10, (int) (std::log10 (1.0f + spectrum[(size_t) bin]) * 6.0f));
            g.setColour (lf.c.withAlpha (0.8f));
            for (int d = 0; d < dots; ++d) g.fillRect (1131.0f + i * 6, 912.0f - d * 7, 4.0f, 4.0f);
        }

        g.setColour (lf.c); g.fillEllipse (39, 944, 13, 13);
        text (g, p.loading ? "WORKING" : "READY", 66, 951, 200, 17, juce::Justification::centredLeft);
    }
};

struct Editor : juce::AudioProcessorEditor
{
    Panel panel;
    Editor (Clonify& c) : AudioProcessorEditor (c), panel (c)
    {
        addAndMakeVisible (panel);
        panel.setBounds (0, 0, 1584, 992);
        panel.setTransform (juce::AffineTransform::scale (0.625f));
        setSize (990, 620);
    }
};

juce::AudioProcessorEditor* Clonify::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Clonify(); }
