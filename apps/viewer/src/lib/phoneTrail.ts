import * as THREE from 'three';
import type { SplatCameras } from '@daycube/api-client';
import type { Vec3 } from './meshFrames';

/** What marks the phone on the scan: a cone pointing the way it looks, and the path walked so far as a line. */
const COLOUR = '#ffb020';

/** The marker's length in stand units (``standUnit``): 15 cm in a room, 1 m in a street. */
const MARKER_UNITS = 0.25;

/** The way the cone's tip points before it is turned. */
const TIP = new THREE.Vector3(0, 1, 0);

/**
 * Owns the marker and the line, which are drawn over the mesh (never hidden by it, so the phone is
 * always found) and released by ``dispose``. The line is the camera path's own samples up to the
 * time shown: the marker, at the phone's interpolated pose, leads its end by less than the gap
 * between two samples.
 */
export class PhoneTrail {
  readonly object = new THREE.Group();
  /** How many of the path's samples are before the time last shown. */
  private walked = 0;
  private readonly line: THREE.Line;
  private readonly marker: THREE.Mesh;
  private readonly heading = new THREE.Vector3();

  constructor(
    private readonly cameras: SplatCameras,
    unit: number
  ) {
    const path = new THREE.BufferGeometry();
    path.setAttribute('position', new THREE.Float32BufferAttribute(cameras.position.flat(), 3));
    path.setDrawRange(0, 0);
    this.line = new THREE.Line(path, new THREE.LineBasicMaterial({ color: COLOUR, depthTest: false }));
    this.line.renderOrder = 1;
    const length = MARKER_UNITS * unit;
    this.marker = new THREE.Mesh(new THREE.ConeGeometry(length / 3, length, 12), new THREE.MeshBasicMaterial({ color: COLOUR, depthTest: false }));
    this.marker.renderOrder = 1;
    this.object.add(this.line, this.marker);
    this.object.visible = false;
  }

  /** The phone at ``position`` looking along ``forward`` (unit) at ``t`` seconds into the capture. */
  update(position: Vec3, forward: Vec3, t: number): void {
    const times = this.cameras.t;
    while (this.walked < times.length && times[this.walked] <= t) this.walked++;
    while (this.walked > 0 && times[this.walked - 1] > t) this.walked--;
    this.line.geometry.setDrawRange(0, this.walked);
    this.marker.position.set(...position);
    this.marker.quaternion.setFromUnitVectors(TIP, this.heading.set(...forward));
  }

  /** Shows the phone's cone, or takes it off while something else (the camera holder's figure) stands in its place; the path stays either way. */
  setMarkerShown(shown: boolean): void {
    this.marker.visible = shown;
  }

  dispose(): void {
    this.object.removeFromParent();
    this.line.geometry.dispose();
    (this.line.material as THREE.Material).dispose();
    this.marker.geometry.dispose();
    (this.marker.material as THREE.Material).dispose();
  }
}
