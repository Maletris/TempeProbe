"""Isolated Fiji Jython script; do not import into the CPython process."""
# mypy: disable-error-code="no-untyped-def,no-untyped-call,var-annotated,arg-type"
# ruff: noqa: E402

import json
import csv
import sys

from net.imagej.patcher import LegacyInjector  # type: ignore[import-not-found]

LegacyInjector.preinit()

from fiji.plugin.trackmate import Logger, Model, Settings, Spot, SpotCollection, TrackMate  # type: ignore[import-not-found]
from fiji.plugin.trackmate.detection import LogDetectorFactory  # type: ignore[import-not-found]
from fiji.plugin.trackmate.io import TmXmlWriter  # type: ignore[import-not-found]
from fiji.plugin.trackmate.tracking.jaqaman import (  # type: ignore[import-not-found]
    JaqamanLinker, SimpleSparseLAPTrackerFactory, SparseLAPFrameToFrameTracker,
)
from fiji.plugin.trackmate.tracking.jaqaman.costmatrix import DefaultCostMatrixCreator  # type: ignore[import-not-found]
from ij.io import Opener  # type: ignore[import-not-found]
from java.io import File  # type: ignore[import-not-found]
from java.lang import Boolean, Double, Integer  # type: ignore[import-not-found]
from java.util import ArrayList, Collections, HashMap  # type: ignore[import-not-found]
from jarray import array  # type: ignore[import-not-found]


def close_one_frame_gaps(spots, graph, tracker):
    # Project rules include real isolated spots as possible segment ends/starts.
    # Use the native sparse LAP solver, but only pass frame-step-two candidates.
    starts = {}
    ends = []
    distance = float(tracker.get('GAP_CLOSING_MAX_DISTANCE'))
    cutoff = distance * distance

    def coords(spot):
        return spot.getFeature('POSITION_X'), spot.getFeature('POSITION_Y')

    def cell(spot):
        x, y = coords(spot)
        return int(x // distance), int(y // distance)

    for spot in spots.iterable(True):
        frame = int(spot.getFeature('FRAME'))
        adjacent = []
        if graph.containsVertex(spot):
            for edge in graph.edgesOf(spot):
                a, b = graph.getEdgeSource(edge), graph.getEdgeTarget(edge)
                adjacent.append(int((b if a == spot else a).getFeature('FRAME')))
        if not any(i < frame for i in adjacent):
            x, y = cell(spot)
            starts.setdefault((frame, x, y), []).append(spot)
        if not any(i > frame for i in adjacent):
            ends.append((frame, spot))
    sources, targets, costs = ArrayList(), ArrayList(), []
    for frame, a in ends:
        x, y = cell(a)
        ax, ay = coords(a)
        for i in range(x - 1, x + 2):
            for j in range(y - 1, y + 2):
                for b in starts.get((frame + 2, i, j), ()):
                    bx, by = coords(b)
                    cost = (ax - bx)**2 + (ay - by)**2
                    if cost <= cutoff:
                        sources.add(a)
                        targets.add(b)
                        costs.append(max(cost, 1e-15))
    if costs:
        matrix = DefaultCostMatrixCreator(sources, targets, array(costs, 'd'),
                                          tracker.get('ALTERNATIVE_LINKING_COST_FACTOR'),
                                          tracker.get('CUTOFF_PERCENTILE'))
        solver = JaqamanLinker(matrix, Logger.VOID_LOGGER)
        if not solver.checkInput() or not solver.process():
            raise RuntimeError(solver.getErrorMessage())
        for entry in solver.getResult().entrySet():
            a, b = entry.getKey(), entry.getValue()
            graph.addVertex(a)
            graph.addVertex(b)
            edge = graph.addEdge(a, b)
            graph.setEdgeWeight(edge, solver.getAssignmentCosts().get(a))


def linking(req, output):
    settings = Settings()
    settings.dt = req['frame_interval_s']
    settings.tstart, settings.tend = 0, req['frames'] - 1
    settings.trackerFactory = SimpleSparseLAPTrackerFactory()
    tracker = settings.trackerFactory.getDefaultSettings()
    tracker.put('LINKING_MAX_DISTANCE', Double(req['link_um']))
    tracker.put('ALLOW_GAP_CLOSING', Boolean(req['max_step'] > 1))
    tracker.put('GAP_CLOSING_MAX_DISTANCE', Double(req['gap_um']))
    tracker.put('MAX_FRAME_GAP', Integer(req['max_step']))
    tracker.put('ALLOW_TRACK_SPLITTING', Boolean(False))
    tracker.put('ALLOW_TRACK_MERGING', Boolean(False))
    settings.trackerSettings = tracker
    model = Model()
    model.setLogger(Logger.VOID_LOGGER)
    model.setPhysicalUnits('um', 's')
    spots = SpotCollection()
    frames = set()
    with open(req['points'], 'rb') as stream:
        for row in csv.DictReader(stream):
            frame = int(row['frame'])
            spot = Spot(float(row['x_um']), float(row['y_um']), 0., .24, float(row['quality']))
            spot.setName(row['point_id'])
            spot.putFeature('POSITION_T', Double(frame * req['frame_interval_s']))
            spots.add(spot, Integer(frame))
            frames.add(frame)
    # Native frame-to-frame LAP walks the frame keys, including explicit empty frames.
    for frame in range(req['frames']):
        if frame not in frames:
            spots.put(frame, Collections.emptyList())
    spots.setVisible(True)
    model.setSpots(spots, False)
    if len(frames) > 1:
        first = HashMap()
        for key in ('LINKING_MAX_DISTANCE', 'LINKING_FEATURE_PENALTIES', 'ALTERNATIVE_LINKING_COST_FACTOR'):
            first.put(key, tracker.get(key))
        adjacent = SparseLAPFrameToFrameTracker(spots, first)
        adjacent.setNumThreads(4)
        if not adjacent.checkInput() or not adjacent.process():
            raise RuntimeError(adjacent.getErrorMessage())
        graph = adjacent.getResult()
        if req['max_step'] == 2:
            close_one_frame_gaps(spots, graph, tracker)
        model.setTracks(graph, False)
    xml = TmXmlWriter(File(output))
    xml.appendModel(model)
    xml.appendSettings(settings)
    xml.appendLog('Project Simple Sparse LAP: consecutive-frame stage, then optional step-two LAP '
                  'including isolated real spots; no synthetic detections.')
    xml.writeToFile()


def main(req, output):
    version = str(TrackMate.PLUGIN_NAME_VERSION)
    if version.split()[-1].lstrip('v') != '7.14.0':
        raise RuntimeError('Unexpected TrackMate version: ' + version)
    if 'points' in req:
        linking(req, output)
        print('FINISHED ' + version)
        return
    path = File(req['image'])
    imp = Opener().openTiff(path.getParent() + File.separator, path.getName())
    if imp is None or imp.getStackSize() != req['frames']:
        raise RuntimeError('Cannot open complete TIFF: ' + str(path))
    try:
        imp.setDimensions(1, 1, req['frames'])
        imp.setOpenAsHyperStack(True)
        cal = imp.getCalibration()
        if (abs(cal.pixelWidth - req['pixel_um']) > req['pixel_um'] * 1e-7
                or abs(cal.pixelHeight - req['pixel_um']) > req['pixel_um'] * 1e-7
                or abs(cal.frameInterval - req['frame_interval_s']) > 1e-12):
            raise RuntimeError('TrackMate TIFF calibration mismatch')
        settings = Settings(imp)
        settings.tstart, settings.tend = req['start'], req['stop'] - 1
        settings.detectorFactory = LogDetectorFactory()
        detector = settings.detectorFactory.getDefaultSettings()
        detector.put('RADIUS', Double(req['radius_um']))
        detector.put('THRESHOLD', Double(req['threshold']))
        detector.put('DO_SUBPIXEL_LOCALIZATION', Boolean(True))
        detector.put('DO_MEDIAN_FILTERING', Boolean(False))
        detector.put('TARGET_CHANNEL', Integer(1))
        settings.detectorSettings = detector
        settings.initialSpotFilterValue = 0.0
        model = Model()
        model.setLogger(Logger.VOID_LOGGER)
        model.setPhysicalUnits('um', 's')
        tm = TrackMate(model, settings)
        tm.setNumThreads(4)
        print('Detecting LoG spots: ' + version)
        sys.stdout.flush()
        if not tm.execDetection():
            raise RuntimeError(tm.getErrorMessage())
        model.getSpots().setVisible(True)
        xml = TmXmlWriter(File(output))
        xml.appendModel(model)
        xml.appendSettings(settings)
        xml.writeToFile()
    finally:
        imp.close()
    print('FINISHED ' + version)


if __name__ == '__main__':
    with open(sys.argv[1], 'rb') as request:
        main(json.load(request), sys.argv[2])
