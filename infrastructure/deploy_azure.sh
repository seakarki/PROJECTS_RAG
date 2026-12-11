
#!/bin/bash
set -euo pipefail

RG="rg-projects-rag-dev"
ACR="projectsragsandbox2026"
VM="rag-test-vm"
ADMIN="azureuser"
LOCATION="westus2"
VM_SIZE="Standard_D2s_v7"

echo "Starting Azure deployment..."

# 1. Create resource group if missing
if ! az group exists --name "$RG" | grep -q true; then
    echo "Creating resource group..."
    az group create \
        --name "$RG" \
        --location "$LOCATION" \
        --output none
else
    echo "Resource group already exists."
fi

# 2. Create ACR if missing
if ! az acr show --name "$ACR" --resource-group "$RG" &>/dev/null; then
    echo "Creating Azure Container Registry..."
    az acr create \
        --resource-group "$RG" \
        --name "$ACR" \
        --sku Basic \
        --location "$LOCATION" \
        --output none
else
    echo "ACR already exists."
fi

# 3. Create VM if missing
if ! az vm show --resource-group "$RG" --name "$VM" &>/dev/null; then
    echo "Creating Ubuntu VM..."
    az vm create \
        --resource-group "$RG" \
        --name "$VM" \
        --location "$LOCATION" \
        --image Ubuntu2204 \
        --size "$VM_SIZE" \
        --admin-username "$ADMIN" \
        --generate-ssh-keys \
        --assign-identity \
        --public-ip-sku Standard \
        --nsg-rule SSH
else
    echo "VM already exists."
fi

# 4. Get ACR resource ID
ACR_ID=$(az acr show \
    --name "$ACR" \
    --resource-group "$RG" \
    --query id -o tsv)

# 5. Get VM managed identity principal ID
PRINCIPAL_ID=$(az vm show \
    --resource-group "$RG" \
    --name "$VM" \
    --query identity.principalId -o tsv)

if [[ -z "$PRINCIPAL_ID" || "$PRINCIPAL_ID" == "None" ]]; then
    echo "ERROR: VM managed identity not found."
    exit 1
fi

# 6. Assign AcrPull using principal ID
EXISTING_ASSIGNMENT=$(az role assignment list \
    --assignee-object-id "$PRINCIPAL_ID" \
    --scope "$ACR_ID" \
    --query "[?roleDefinitionName=='AcrPull'].id | [0]" \
    --output tsv)

if [[ -z "$EXISTING_ASSIGNMENT" || "$EXISTING_ASSIGNMENT" == "None" ]]; then
    echo "Assigning AcrPull permission..."
    az role assignment create \
        --assignee-object-id "$PRINCIPAL_ID" \
        --assignee-principal-type ServicePrincipal \
        --role AcrPull \
        --scope "$ACR_ID"
else
    echo "AcrPull permission already exists."
fi

# 7. Display connection information
echo ""
echo "Deployment complete!"

az vm show \
    --resource-group "$RG" \
    --name "$VM" \
    --show-details \
    --query "{VM:name, PublicIP:publicIps, State:powerState}" \
    --output table

echo "ACR login server:"
az acr show \
    --resource-group "$RG" \
    --name "$ACR" \
    --query loginServer \
    --output tsv

# chmod +x infrastructure/deploy_azure.sh
# ./infrastructure/deploy_azure.sh
#ssh azureuser@20.69.108.241
#sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2
#docker --version

#curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash 
#az login --identity
#az acr login --name projectsragsandbox2026