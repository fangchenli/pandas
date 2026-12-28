// The Azure resources of the pipeline, all in the resource group they are deployed to:
// an AKS cluster with a pool of workers that grows from zero, a storage account with the
// raw and the curated container, a registry for the image, and an identity that lets the
// pods read and write the data without a key.

param location string = resourceGroup().location

@description('Of the machine that runs Kubernetes itself and Ray\'s head.')
param headSize string = 'Standard_D8as_v5'

param workerSize string = 'Standard_E16ads_v6'

@maxValue(3)
@description('At most three: the region has 65 vCPUs in all for this subscription.')
param mostWorkers int = 3

@description('Zone 2 does not have the workers\' machines for this subscription.')
param zone string = '1'

@description('GiB of the workers\' own disk, for the system and temporary files.')
param workerDisk int = 400

var suffix = uniqueString(resourceGroup().id)
var tags = { project: 'lazy-pandas', purpose: 'temporary cluster test' }

resource storage 'Microsoft.Storage/storageAccounts@2024-01-01' = {
  name: 'lazypandas${suffix}'
  location: location
  tags: tags
  kind: 'StorageV2'
  sku: { name: 'Standard_LRS' }
  properties: {
    // folders that can be renamed, so that a table appears at once
    isHnsEnabled: true
    accessTier: 'Hot'
    allowBlobPublicAccess: false
    allowSharedKeyAccess: false
    minimumTlsVersion: 'TLS1_2'
    supportsHttpsTrafficOnly: true
  }

  resource blobs 'blobServices' = {
    name: 'default'

    resource raw 'containers' = { name: 'raw' }
    resource curated 'containers' = { name: 'curated' }
  }
}

resource registry 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: 'lazypandas${suffix}'
  location: location
  tags: tags
  sku: { name: 'Basic' }
  properties: { adminUserEnabled: false }
}

resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: 'lazy-pandas-pipeline'
  location: location
  tags: tags

  // the service account of the pods
  resource pods 'federatedIdentityCredentials' = {
    name: 'pipeline'
    properties: {
      issuer: cluster.properties.oidcIssuerProfile.issuerURL
      subject: 'system:serviceaccount:default:pipeline'
      audiences: ['api://AzureADTokenExchange']
    }
  }
}

resource cluster 'Microsoft.ContainerService/managedClusters@2024-09-01' = {
  name: 'lazy-pandas'
  location: location
  tags: tags
  sku: { name: 'Base', tier: 'Free' }
  identity: { type: 'SystemAssigned' }
  properties: {
    dnsPrefix: 'lazy-pandas'
    oidcIssuerProfile: { enabled: true }
    securityProfile: { workloadIdentity: { enabled: true } }
    networkProfile: { networkPlugin: 'azure', networkPluginMode: 'overlay' }
    autoScalerProfile: {
      'scale-down-unneeded-time': '5m'
      'scale-down-delay-after-add': '5m'
    }
    agentPoolProfiles: [
      {
        name: 'system'
        mode: 'System'
        count: 1
        vmSize: headSize
        availabilityZones: [zone]
        osDiskSizeGB: 128
      }
      {
        name: 'workers'
        mode: 'User'
        count: 0
        minCount: 0
        maxCount: mostWorkers
        enableAutoScaling: true
        vmSize: workerSize
        availabilityZones: [zone]
        // on the machine's NVMe disk, where the pods' temporary files are then too
        osDiskType: 'Ephemeral'
        osDiskSizeGB: workerDisk
        nodeLabels: { pool: 'workers' }
        nodeTaints: ['pool=workers:NoSchedule']
      }
    ]
  }
}

var blobDataContributor = 'ba92f5b4-2d11-453d-a403-e96b0029c9fe'
var acrPull = '7f951dda-4ed3-4680-a7ca-43fe172d538d'

resource readsAndWrites 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: storage
  name: guid(storage.id, identity.id, blobDataContributor)
  properties: {
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId(
      'Microsoft.Authorization/roleDefinitions',
      blobDataContributor
    )
  }
}

resource pullsImage 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: registry
  name: guid(registry.id, cluster.id, acrPull)
  properties: {
    principalId: cluster.properties.identityProfile.kubeletidentity.objectId
    principalType: 'ServicePrincipal'
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', acrPull)
  }
}

output account string = storage.name
output registry string = registry.name
output cluster string = cluster.name
output identity string = identity.properties.clientId
