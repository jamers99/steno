import QtQuick
import Quickshell
import Quickshell.Io
import qs.Commons
import qs.Commons as Commons
import qs.Ui
import "Model.js" as Model

// Steno Live in the bar: a record dot (dim when idle, red while recording, amber when
// muted) with the elapsed time, and a card with the live transcript and controls.
//
// It watches the state file the service rewrites whenever something changes, so an
// idle widget runs no timers or processes. Commands go through the `steno` CLI, always
// as an argument list, never through a shell.
BarWidget {
  id: root
  moduleName: "jamers99.steno"
  implicitWidth: button.implicitWidth
  implicitHeight: button.implicitHeight

  Commons.Translations { id: strings; directory: Qt.resolvedUrl("i18n") }

  readonly property string home: Quickshell.env("HOME")
  readonly property string runtimeDir: Quickshell.env("XDG_RUNTIME_DIR")
  readonly property string cli: home + "/.local/bin/steno"
  readonly property string statePath: runtimeDir + "/steno/state.json"

  // The service's state as last written (null: not running).
  property var svc: null
  readonly property string phase: Model.phase(svc)
  readonly property bool live: phase === "recording" || phase === "muted"
  property double nowMs: Date.now()

  property bool popupOpen: false
  function close() { popupOpen = false }

  // What the card shows: the current (or last) meeting's lines and speakers.
  property var lines: []
  property int linesTotal: 0
  property string shownMeeting: ""
  property string shownTitle: ""
  property var speakerList: []
  property string flash: ""

  readonly property color recordColor: Commons.Color.urgent
  readonly property color mutedColor: Commons.Color.warning
  readonly property color textColor: Commons.Color.popups.text
  readonly property color dimText: Qt.darker(textColor, 1.5)
  // Speaker colours that read on light and dark themes alike.
  readonly property real speakerLightness: textColor.hslLightness > 0.5 ? 0.7 : 0.38
  function speakerColor(label) { return Qt.hsla(Model.hue(label), 0.6, speakerLightness, 1) }

  function run(args) {
    Quickshell.execDetached([cli].concat(args))
  }

  // ---------------------------------------------------------------- state

  FileView {
    id: stateFile
    path: root.statePath
    watchChanges: true
    printErrors: false
    onLoaded: root.applyState(text())
    onLoadFailed: root.svc = null
    onFileChanged: reload()
  }

  // The file can't be watched before the service creates it; look again now and then.
  Timer {
    interval: 5000
    repeat: true
    running: root.svc === null
    onTriggered: stateFile.reload()
  }

  function applyState(raw) {
    var v = Model.parse(raw)
    if (v === null) return // caught mid-write; the next change event reads it again
    var before = svc ? svc.lines : -1
    var meetingBefore = svc ? svc.meeting_id : null
    svc = v
    if (popupOpen && (v.lines !== before || v.meeting_id !== meetingBefore)) refreshLines()
  }

  // Ticks only while a meeting is live, for the elapsed time.
  Timer {
    interval: 1000
    repeat: true
    running: root.live
    triggeredOnStart: true
    onTriggered: root.nowMs = Date.now()
  }

  // ---------------------------------------------------------------- data for the card

  Process {
    id: linesProc
    property bool again: false
    stdout: StdioCollector {
      onStreamFinished: {
        var d = Model.parseReply(text)
        if (d !== null) {
          var meeting = String(d.meeting || "")
          var fresh = Model.lines(d, 200)
          if (meeting !== root.shownMeeting || Number(d.since) === 0) root.lines = fresh
          else root.lines = root.lines.concat(fresh).slice(-200)
          root.shownMeeting = meeting
          root.shownTitle = Model.clip(d.title || "", 80)
          root.linesTotal = Number(d.total) || 0
        }
        if (linesProc.again) { linesProc.again = false; root.refreshLines() }
      }
    }
  }

  Process {
    id: speakersProc
    stdout: StdioCollector {
      onStreamFinished: {
        var d = Model.parseReply(text)
        if (d !== null) root.speakerList = Model.speakers(d, 12)
      }
    }
  }

  function refreshLines() {
    if (svc === null) return
    if (linesProc.running) { linesProc.again = true; return }
    var meeting = svc.meeting_id ? String(svc.meeting_id) : ""
    var since = (meeting !== "" && meeting === shownMeeting) ? linesTotal : 0
    // A meeting just opened: only its recent part is needed.
    if (since === 0 && svc.lines > 200) since = svc.lines - 200
    linesProc.command = [cli, "lines", "since=" + since, "--json"]
    linesProc.running = true
    if (!speakersProc.running) {
      speakersProc.command = [cli, "speakers", "--json"]
      speakersProc.running = true
    }
  }

  onPopupOpenChanged: {
    if (popupOpen) {
      stateFile.reload()
      shownMeeting = ""
      refreshLines()
    }
  }

  // ---------------------------------------------------------------- the bar

  WidgetButton {
    id: button
    anchors.fill: parent
    bar: root.bar
    // md-record; md-microphone_off when muted
    text: (root.phase === "muted" ? "\u{F036D}" : "\u{F044A}")
          + (root.live ? " " + Model.elapsed(root.svc.started_at, root.nowMs) : "")
    foreground: root.phase === "muted" ? root.mutedColor
              : root.phase === "recording" ? root.recordColor
              : (root.bar ? root.bar.barForeground : Commons.Color.foreground)
    dimmed: !root.live
    tooltipText: root.phase === "off" ? strings.t("tooltip.off")
               : root.phase === "muted" ? strings.t("tooltip.muted")
               : root.live ? strings.t("tooltip.recording").arg(Model.elapsed(root.svc.started_at, root.nowMs))
               : strings.t("tooltip.idle")
    onPressed: function(mouseButton) {
      if (mouseButton === Qt.MiddleButton && root.live) root.run(["toggle-mute"])
      else root.popupOpen = !root.popupOpen
    }
  }

  // ---------------------------------------------------------------- the card

  component Label: Text {
    textFormat: Text.PlainText
    color: root.textColor
    font.family: Style.font.family
    font.pixelSize: Style.font.body
    wrapMode: Text.Wrap
  }

  PopupCard {
    id: popup
    anchorItem: root
    bar: root.bar
    owner: root
    open: root.popupOpen
    contentWidth: popup.fittedContentWidth(Style.space(440))
    contentHeight: popup.fittedContentHeight(column.implicitHeight)

    Column {
      id: column
      width: parent.width
      spacing: Style.space(8)

      // Header: title and what's happening.
      Row {
        width: parent.width
        spacing: Style.space(8)

        Rectangle {
          width: Style.space(10); height: width; radius: width / 2
          anchors.verticalCenter: parent.verticalCenter
          color: root.phase === "muted" ? root.mutedColor : root.live ? root.recordColor : root.dimText
        }

        Label {
          visible: root.shownMeeting === ""
          width: parent.width - Style.space(18)
          font.pixelSize: Style.font.subtitle
          font.bold: true
          wrapMode: Text.NoWrap
          text: "Steno Live"
        }

        // The meeting's title: click to rename it, Enter to save.
        TextField {
          id: titleField
          visible: root.shownMeeting !== ""
          width: parent.width - Style.space(18)
          anchors.verticalCenter: parent.verticalCenter
          foreground: root.textColor
          font.pixelSize: Style.font.subtitle
          font.bold: true
          placeholderText: strings.t("title.untitled")
          background.opacity: activeFocus || hovered ? 1 : 0
          maximumLength: 120
          readonly property string current: root.live ? (root.svc.title || "") : root.shownTitle
          onCurrentChanged: if (!activeFocus) text = current
          Component.onCompleted: text = current
          onAccepted: {
            var title = Model.cleanName(text, 120)
            if (title !== "" && title !== current) {
              root.run(["rename", "title=" + title, "meeting=" + root.shownMeeting])
              root.shownTitle = title
            }
            focus = false
          }
          onActiveFocusChanged: if (!activeFocus) text = current
        }
      }

      Label {
        width: parent.width
        color: root.dimText
        text: {
          if (root.phase === "off") return strings.t("status.off")
          if (!root.live) return root.shownMeeting !== "" ? strings.t("lastMeeting") : strings.t("status.idle")
          var parts = [root.phase === "muted" ? strings.t("status.muted")
                       : strings.t("status.recording") + " " + Model.elapsed(root.svc.started_at, root.nowMs)]
          if (root.svc.in_call) parts.push(root.svc.call_app ? strings.t("mode.callWith").arg(Model.clip(root.svc.call_app, 30)) : strings.t("mode.call"))
          else parts.push(strings.t("mode.room"))
          parts.push(strings.tn("lines", root.svc.lines).arg(Commons.I18n.formatNumber(root.svc.lines)))
          return parts.join(" · ")
        }
      }

      // Model, recovery and after-meeting progress, and errors.
      Label {
        width: parent.width
        visible: text !== ""
        color: (root.svc && (root.svc.error || root.svc.model_status === "failed")) ? root.recordColor : root.dimText
        font.pixelSize: Style.font.caption
        text: {
          var s = root.svc
          if (!s) return ""
          if (s.error) return Model.clip(s.error, 300)
          if (s.model_status === "failed") return strings.t("model.failed").arg(Model.clip(s.model_error || "", 200))
          if (s.model_status === "downloading") return strings.t("model.downloading").arg(Commons.I18n.formatNumber(Math.round((s.model_progress || 0) * 100)))
          if (s.model_status === "loading" && root.live) return strings.t("model.loading")
          if (s.recovering && s.recovering.length > 0) return strings.t("recovering")
          if (s.finalizing) return strings.t("finalizing").arg(Commons.I18n.formatNumber(Math.round((s.finalizing.progress || 0) * 100)))
          return ""
        }
      }

      // The transcript.
      Rectangle {
        width: parent.width
        height: Style.space(260)
        visible: root.phase !== "off"
        color: "transparent"
        border.color: Qt.rgba(root.textColor.r, root.textColor.g, root.textColor.b, 0.12)
        border.width: 1
        radius: Style.space(4)

        Label {
          anchors.centerIn: parent
          width: parent.width - Style.space(24)
          horizontalAlignment: Text.AlignHCenter
          visible: root.lines.length === 0
          color: root.dimText
          text: strings.t("empty")
        }

        ListView {
          id: transcript
          anchors.fill: parent
          anchors.margins: Style.space(8)
          clip: true
          spacing: Style.space(4)
          model: root.lines
          boundsBehavior: Flickable.StopAtBounds
          // Follow new lines unless the user scrolled up to read.
          property bool following: true
          onMovementEnded: following = atYEnd
          onCountChanged: if (following) Qt.callLater(positionViewAtEnd)

          delegate: Column {
            required property var modelData
            width: ListView.view.width
            spacing: 0

            Row {
              spacing: Style.space(6)
              Label {
                wrapMode: Text.NoWrap
                font.pixelSize: Style.font.caption
                color: root.dimText
                text: modelData.clock
              }
              Label {
                wrapMode: Text.NoWrap
                font.pixelSize: Style.font.caption
                font.bold: true
                color: modelData.mark ? root.mutedColor
                     : root.speakerColor(modelData.speaker)
                text: modelData.mark ? "★ " + modelData.text : modelData.who
              }
            }
            Label {
              width: parent.width
              visible: !modelData.mark
              text: modelData.text
            }
          }
        }
      }

      // Controls.
      Row {
        spacing: Style.space(6)
        visible: root.phase !== "off"

        Button {
          text: root.live ? strings.t("action.stop") : strings.t("action.start")
          bordered: true
          onClicked: root.run([root.live ? "stop" : "start"])
        }
        Button {
          visible: root.live
          text: root.phase === "muted" ? strings.t("action.resume") : strings.t("action.mute")
          bordered: true
          onClicked: root.run([root.phase === "muted" ? "resume" : "mute"])
        }
        Button {
          visible: !root.live && root.svc !== null && !!root.svc.resumable
          text: strings.t("action.continue")
          bordered: true
          onClicked: root.run(["start", "--resume"])
        }
        Button {
          visible: root.shownMeeting !== ""
          iconText: "\u{F0770}" // md-folder_open
          tooltipText: strings.t("action.openFolder")
          onClicked: {
            Quickshell.execDetached(["xdg-open", root.home + "/.local/share/steno/meetings/" + root.shownMeeting])
            root.close()
          }
        }
      }

      Row {
        visible: root.phase === "off"
        Button {
          text: strings.t("action.startService")
          bordered: true
          onClicked: Quickshell.execDetached(["systemctl", "--user", "start", "steno"])
        }
      }

      // Quick markers: a timestamped ★ line in the transcript.
      Column {
        width: parent.width
        spacing: Style.space(4)
        visible: root.phase === "recording"

        Row {
          spacing: Style.space(6)
          Repeater {
            model: ["action", "decision", "important"]
            delegate: Button {
              required property string modelData
              text: "★ " + strings.t("mark." + modelData)
              bordered: true
              onClicked: {
                root.run(["mark", modelData])
                root.flash = strings.t("marked").arg(strings.t("mark." + modelData))
                flashTimer.restart()
              }
            }
          }
        }
        Label {
          visible: root.flash !== ""
          font.pixelSize: Style.font.caption
          color: root.dimText
          text: root.flash
        }
        Timer { id: flashTimer; interval: 2500; onTriggered: root.flash = "" }
      }

      // Speakers: give a label a name (for this meeting; Claude can also save a voice).
      Column {
        width: parent.width
        spacing: Style.space(4)
        visible: root.speakerList.length > 0 && root.phase !== "off"

        Label {
          font.pixelSize: Style.font.caption
          font.bold: true
          color: root.dimText
          text: strings.t("speakers")
        }

        Repeater {
          model: root.speakerList
          delegate: Row {
            required property var modelData
            spacing: Style.space(8)
            width: column.width

            Label {
              width: Style.space(56)
              anchors.verticalCenter: parent.verticalCenter
              wrapMode: Text.NoWrap
              elide: Text.ElideRight
              font.bold: true
              color: root.speakerColor(modelData.key)
              text: modelData.key
            }
            TextField {
              width: Style.space(130)
              anchors.verticalCenter: parent.verticalCenter
              placeholderText: strings.t("speaker.namePlaceholder")
              text: modelData.name
              font.family: Style.font.family
              onAccepted: {
                var name = Model.cleanName(text)
                if (name !== "") root.run(["name", "speaker=" + modelData.key, "name=" + name, "meeting=" + root.shownMeeting])
              }
            }
            Label {
              width: parent.width - Style.space(202)
              anchors.verticalCenter: parent.verticalCenter
              wrapMode: Text.NoWrap
              elide: Text.ElideRight
              font.pixelSize: Style.font.caption
              color: root.dimText
              text: modelData.sample
            }
          }
        }
      }

      Label {
        visible: root.live
        font.pixelSize: Style.font.caption
        color: root.dimText
        text: strings.t("saved")
      }
    }
  }
}
